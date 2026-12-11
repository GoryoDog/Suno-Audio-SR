"""Bounded-memory signal diagnostics for a generated candidate.

These are deliberately conservative warnings, not a perceptual quality score.
AudioSR also estimates its own cutoff; even the configured input band is not
an exact preservation invariant of the upstream model. Only controlled public
fixtures may use these flags as regression gates.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import welch


FFT_SIZE = 4096
MAX_WINDOWS = 128
HIGH_BAND_HZ = 12000.0
HIGH_BAND_MIN_FRACTION = 0.95
HIGH_BAND_MIN_INCREASE = 0.50
SHAPE_MIN_TOTAL_VARIATION = 0.60
SHAPE_MIN_LOG_RMSE_DB = 12.0
MIN_REFERENCE_POWER = 1e-12


def _audio(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        array = array[:, None]
    if (array.ndim != 2 or not len(array) or array.shape[1] not in (1, 2)
            or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array)):
        raise ValueError("Candidate diagnostics require real mono/stereo frames x channels audio.")
    # Avoid a whole-track float64 copy or a whole-track finite-check mask.
    for start in range(0, len(array), 65536):
        if not np.isfinite(array[start:start + 65536]).all():
            raise ValueError("Candidate diagnostics received NaN or infinity.")
    return array


def _spectrum(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    length = min(FFT_SIZE, len(audio))
    count = min(MAX_WINDOWS, math.ceil(len(audio) / length))
    starts = np.linspace(0, len(audio) - length, count, dtype=np.int64)
    power = np.zeros(FFT_SIZE // 2 + 1, dtype=np.float64)
    for start in starts:
        # Only one small, linked-channel window is converted at a time.
        mid = audio[start:start + length].mean(axis=1, dtype=np.float64)
        frequencies, density = welch(
            mid, fs=sample_rate, window="hann", nperseg=length,
            noverlap=0, nfft=FFT_SIZE, detrend=False, scaling="density",
        )
        power += density
    # Integrate discrete PSD bins into mean-square power.
    power *= (sample_rate / FFT_SIZE) / count
    if not np.isfinite(power).all():
        raise ValueError("Candidate diagnostic power overflowed.")
    return frequencies, power, count, length


def _power_between(frequencies: np.ndarray, power: np.ndarray, low: float, high: float) -> float:
    return float(np.sum(power[(frequencies >= low) & (frequencies < high)]))


def _summary(frequencies: np.ndarray, power: np.ndarray, sample_rate: int) -> dict:
    total = float(power.sum())
    bands = []
    nyquist = sample_rate / 2
    for low, high in ((0.0, 2000.0), (2000.0, 6000.0), (6000.0, 12000.0), (12000.0, nyquist)):
        upper = min(high, nyquist)
        # The last interval includes the real-valued Nyquist bin.
        value = _power_between(frequencies, power, low, np.nextafter(upper, math.inf)
                               if upper == nyquist else upper) if low < upper else 0.0
        bands.append({"lower_hz": low, "upper_hz": max(low, upper), "power": value,
                      "power_fraction": value / total if total > 0 else 0.0})
    ac_power = float(power[frequencies >= 80.0].sum())
    high_power = float(power[frequencies >= HIGH_BAND_HZ].sum())
    return {
        "sampled_mid_power": total,
        "sampled_mid_rms": math.sqrt(total),
        "bands": bands,
        "ac_power_above_80hz": ac_power,
        "high_band_lower_hz": HIGH_BAND_HZ,
        "high_band_fraction_of_ac_power": high_power / ac_power if ac_power > 0 else 0.0,
    }


def _shape(frequencies: np.ndarray, reference: np.ndarray, candidate: np.ndarray,
           upper_hz: float) -> dict:
    lower_hz = 80.0
    result = {"lower_hz": lower_hz, "upper_hz": upper_hz,
              "interpretation": "Configured input-band spectral comparison; not an upstream preservation invariant.",
              "available": False}
    if upper_hz <= lower_hz:
        return result
    edges = np.concatenate(([lower_hz], np.arange(250.0, upper_hz, 250.0), [upper_hz]))
    ref = np.array([_power_between(frequencies, reference, low, high)
                    for low, high in zip(edges[:-1], edges[1:])])
    cand = np.array([_power_between(frequencies, candidate, low, high)
                     for low, high in zip(edges[:-1], edges[1:])])
    ref_total, cand_total = float(ref.sum()), float(cand.sum())
    if ref_total < MIN_REFERENCE_POWER or cand_total < MIN_REFERENCE_POWER:
        return result
    ref /= ref_total
    cand /= cand_total
    # Normalize each spectrum by its own band power to remove a common gain.
    # A small energy-fraction floor prevents zero bins from creating infinity.
    log_ratio = 10 * np.log10(np.maximum(cand, 1e-6) / np.maximum(ref, 1e-6))
    weights = (ref + cand) * 0.5
    result.update({
        "available": True,
        "bucket_width_hz": 250.0,
        "reference_power": ref_total,
        "candidate_power": cand_total,
        "relative_gain_db": 10 * math.log10(cand_total / ref_total),
        "normalized_total_variation": float(np.abs(cand - ref).sum() * 0.5),
        "energy_weighted_log_shape_rmse_db": float(np.sqrt(np.sum(weights * log_ratio ** 2))),
    })
    return result


def analyze_candidate(reference: np.ndarray, candidate: np.ndarray, sample_rate: int, *,
                      engine: str, cutoff_hz: float | None = None) -> dict:
    """Measure sampled Mid spectra and flag gross SR spectral anomalies.

    At most 128 independent 4096-sample windows per signal are processed. Long
    files are sampled uniformly, so short artifacts between windows can escape
    this diagnostic. Waveform phase, timing, vocals and listening quality are
    deliberately outside its claims. The caller never substitutes the source.
    """
    if not 8000 <= sample_rate <= 192000:
        raise ValueError("Unsupported diagnostic sample rate.")
    if cutoff_hz is not None and (not math.isfinite(cutoff_hz) or cutoff_hz <= 0):
        raise ValueError("Diagnostic cutoff must be finite and positive.")
    source, proposed = _audio(reference), _audio(candidate)
    if len(source) != len(proposed):
        raise ValueError("Candidate diagnostic frame counts differ.")
    frequencies, ref_power, count, length = _spectrum(source, sample_rate)
    _, cand_power, _, _ = _spectrum(proposed, sample_rate)
    ref = _summary(frequencies, ref_power, sample_rate)
    cand = _summary(frequencies, cand_power, sample_rate)
    is_sr = engine in {"audiosr", "universr"}
    upper = min(0.8 * cutoff_hz, sample_rate / 2) if cutoff_hz is not None else 0.0
    shape = _shape(frequencies, ref_power, cand_power, upper) if is_sr else None
    flags, warnings = [], []
    if is_sr and ref["ac_power_above_80hz"] >= MIN_REFERENCE_POWER:
        if cand["ac_power_above_80hz"] < max(MIN_REFERENCE_POWER, ref["ac_power_above_80hz"] * 1e-8):
            flags.append("candidate_nearly_silent")
            warnings.append("SR candidate is nearly silent relative to the input. Inspect the candidate before fusion.")
        if (cand["high_band_fraction_of_ac_power"] >= HIGH_BAND_MIN_FRACTION
                and cand["high_band_fraction_of_ac_power"] - ref["high_band_fraction_of_ac_power"] >= HIGH_BAND_MIN_INCREASE):
            flags.append("extreme_high_band_dominance")
            warnings.append("SR candidate energy is overwhelmingly above 12 kHz compared with the input; this may indicate generated high-frequency noise.")
        if (shape["available"]
                and shape["normalized_total_variation"] >= SHAPE_MIN_TOTAL_VARIATION
                and shape["energy_weighted_log_shape_rmse_db"] >= SHAPE_MIN_LOG_RMSE_DB):
            flags.append("gross_input_band_spectral_shift")
            warnings.append("SR candidate has a large spectral redistribution inside the configured input band. Inspect vocals, instruments and noise; this is a diagnostic warning, not a quality verdict.")
    return {
        "schema_version": 1,
        "purpose": "Signal consistency diagnostics only; absence of flags does not establish perceptual quality.",
        "engine": engine,
        "sample_rate": sample_rate,
        "method": {"name": "uniformly_sampled_welch_mid", "fft_size": FFT_SIZE,
                   "window_frames": length, "windows_per_signal": count, "max_windows": MAX_WINDOWS,
                   "channels": "mono Mid", "whole_track_coverage": len(source) <= count * length,
                   "limitation": "Uniformly sampled windows can miss brief artifacts; phase and local timing are not assessed."},
        "reference": ref,
        "candidate": cand,
        "configured_input_band_shape": shape,
        "warning_thresholds": {
            "high_band_min_fraction": HIGH_BAND_MIN_FRACTION,
            "high_band_min_fraction_increase": HIGH_BAND_MIN_INCREASE,
            "shape_min_total_variation": SHAPE_MIN_TOTAL_VARIATION,
            "shape_min_log_rmse_db": SHAPE_MIN_LOG_RMSE_DB,
        },
        "flags": flags,
        "warnings": warnings,
    }
