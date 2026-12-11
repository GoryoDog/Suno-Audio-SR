"""Length-preserving audio plumbing, independent of any neural network.

All arrays are frames x channels float32. The overlap-add code deliberately
normalizes weights: it does not assume an ideal COLA grid or complete last chunk.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


MAX_AUDIO_SAMPLES = 50_000_000


def validate_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] not in (1, 2):
        raise ValueError("Audio must contain at least one frame and one or two channels.")
    if not 8000 <= sample_rate <= 192000:
        raise ValueError("Supported sample rates are 8,000 to 192,000 Hz.")
    if not np.isfinite(x).all():
        raise ValueError("Audio contains NaN or infinity.")
    return np.ascontiguousarray(x)


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    info = sf.info(str(path))
    # Bound accidental resource use before loading the file, not afterwards.
    if info.frames * info.channels > MAX_AUDIO_SAMPLES:
        raise ValueError("Input exceeds 50 million samples. Use an excerpt or split long files before model inference.")
    _validate_container_extent(path)
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if info.format in ("WAV", "WAVEX", "RF64", "AIFF", "FLAC") and len(audio) != info.frames:
        raise ValueError(
            f"Incomplete audio: decoded {len(audio)} frames, expected {info.frames}; the file may be truncated."
        )
    return validate_audio(audio, rate), int(rate)


def _validate_container_extent(path: Path) -> None:
    """Reject truncated WAV/RF64/AIFF before libsndfile clamps frame counts.

    Ordinary WAV's unspecified stream sizes are not exact lengths. RF64 uses
    ds64's 64-bit RIFF/data lengths. Other containers keep decoder validation.
    """
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) < 12:
            return
        is_aiff = header[:4] == b"FORM" and header[8:12] in (b"AIFF", b"AIFC")
        is_wave = header[:4] in (b"RIFF", b"RIFX", b"RF64") and header[8:12] == b"WAVE"
        if not is_wave and not is_aiff:
            return
        is_rf64 = header[:4] == b"RF64"
        byteorder = "big" if is_aiff or header[:4] == b"RIFX" else "little"
        kind = "AIFF" if is_aiff else "WAV"
        file_size = os.fstat(handle.fileno()).st_size
        declared = int.from_bytes(header[4:8], byteorder)
        data_size = None
        extended_sizes = {}
        if is_rf64:
            ds_header = handle.read(8)
            ds_size = int.from_bytes(ds_header[4:8], "little")
            if ds_header[:4] != b"ds64" or ds_size < 28 or 20 + ds_size > file_size:
                raise ValueError("Truncated WAV: RF64 ds64 size information is incomplete.")
            ds = handle.read(28)
            declared = int.from_bytes(ds[:8], "little")
            data_size = int.from_bytes(ds[8:16], "little")
            table_count = int.from_bytes(ds[24:28], "little")
            if table_count > (ds_size - 28) // 12:
                raise ValueError("Truncated WAV: RF64 ds64 length table is incomplete.")
            for _ in range(table_count):
                entry = handle.read(12)
                extended_sizes.setdefault(entry[:4], []).append(int.from_bytes(entry[4:], "little"))
        unspecified = not is_aiff and not is_rf64 and declared in (0, 0xFFFFFFFF)
        container_end = file_size if unspecified else declared + 8
        if container_end > file_size:
            raise ValueError(f"Truncated {kind}: container length extends past the end of the file.")
        position = 12
        while position + 8 <= container_end:
            handle.seek(position)
            chunk = handle.read(8)
            size = int.from_bytes(chunk[4:8], byteorder)
            if chunk[:4] == b"data" and size == 0xFFFFFFFF:
                if not is_rf64:
                    return
                size = data_size
            elif is_rf64 and size == 0xFFFFFFFF:
                lengths = extended_sizes.get(chunk[:4], [])
                if not lengths:
                    raise ValueError("Truncated WAV: RF64 chunk has no declared 64-bit length.")
                size = lengths.pop(0)
            next_position = position + 8 + size
            if next_position > file_size or next_position > container_end:
                raise ValueError(f"Truncated {kind}: a declared chunk extends past the available audio.")
            if chunk[:4] == (b"SSND" if is_aiff else b"data"):
                return
            position = next_position + (size & 1)


def convert_rate(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    expected = (len(audio) * target_rate + source_rate - 1) // source_rate
    if expected * audio.shape[1] > MAX_AUDIO_SAMPLES:
        raise ValueError("Resampled audio exceeds 50 million samples. Use an excerpt or split the file.")
    if source_rate == target_rate:
        return np.array(audio, dtype=np.float32, copy=True)
    divisor = math.gcd(source_rate, target_rate)
    result = resample_poly(
        audio,
        target_rate // divisor,
        source_rate // divisor,
        axis=0,
        window=("kaiser", 8.6),
        padtype="constant",
    )
    # scipy's exact convention is ceil(N * target / source).
    if len(result) != expected:
        raise RuntimeError("Resampler violated the documented frame-count convention.")
    return np.asarray(result, dtype=np.float32)


def chunk_starts(frames: int, chunk: int, overlap: int) -> list[int]:
    if frames < 1 or chunk < 1 or overlap < 0 or overlap * 2 > chunk:
        raise ValueError("Require frames/chunk > 0 and 0 <= overlap <= chunk/2.")
    starts = [0]
    while starts[-1] + chunk < frames:
        starts.append(starts[-1] + chunk - overlap)
    return starts


def process_chunks(
    audio: np.ndarray,
    transform: Callable[[np.ndarray, int], np.ndarray],
    *,
    chunk: int,
    overlap: int,
    context: int,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Infer chunks with real context, discard context, normalize overlap-add.

    Model boundaries receive reflected padding only when no more real samples
    exist. This is an engineering choice, not exact full-file model equivalence.
    The transform must preserve frames/channels and return finite samples.
    """
    if context < 0:
        raise ValueError("Context must be nonnegative.")
    if audio.ndim != 2 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Chunk input must be a finite nonempty frames x channels array.")
    starts = chunk_starts(len(audio), chunk, overlap)
    output = np.zeros(audio.shape, dtype=np.float64)
    weights = np.zeros((len(audio), 1), dtype=np.float64)
    block_length = chunk + 2 * context
    for index, start in enumerate(starts):
        end = min(start + chunk, len(audio))
        real_start = max(0, start - context)
        real_end = min(len(audio), start + chunk + context)
        before = max(0, context - start)
        after = block_length - before - (real_end - real_start)
        segment = audio[real_start:real_end]
        if before or after:
            segment = np.pad(
                segment,
                ((before, after), (0, 0)),
                mode="reflect" if len(segment) > 1 else "edge",
            )
        predicted = np.asarray(transform(segment.copy(), index), dtype=np.float32)
        if predicted.shape != segment.shape:
            raise RuntimeError(
                f"Model changed frame/channel shape: {segment.shape} -> {predicted.shape}."
            )
        if not np.isfinite(predicted).all():
            raise RuntimeError("Model produced NaN or infinity; no output was published.")
        kept = predicted[context : context + end - start]
        fade = min(overlap, len(kept))
        weight = np.ones((len(kept), 1), dtype=np.float64)
        # Open-interval ramps prevent zero weights for one-sample final overlaps.
        if fade:
            ramp = np.arange(1, fade + 1, dtype=np.float64) / (fade + 1)
            if index:
                weight[:fade, 0] *= ramp
            if index + 1 < len(starts):
                weight[-fade:, 0] *= ramp[::-1]
        output[start:end] += kept * weight
        weights[start:end] += weight
        if progress is not None:
            progress((index + 1) / len(starts))
    if np.any(weights <= 0):
        raise RuntimeError("Uncovered samples in overlap-add.")
    return np.asarray(output / weights, dtype=np.float32)


def validate_paths(input_path: Path, output_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file is missing: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must differ; the original is never overwritten.")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Output already exists: {output_path}")


def save_exclusive(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Publish a complete float WAV using an atomic, no-replace hard link.

    File systems without hard links fail explicitly instead of risking an
    overwritten source or exposing a partly-written candidate as a final WAV.
    """
    audio = validate_audio(audio, sample_rate)
    if path.suffix.lower() != ".wav":
        raise ValueError("Worker output must use a .wav extension (32-bit float WAV).")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".sonora-", suffix=".wav", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            sf.write(handle, audio, sample_rate, subtype="FLOAT", format="WAV")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
