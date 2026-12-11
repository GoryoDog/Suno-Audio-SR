# Changelog

## 0.2.0 — 2026-12-11

- Add GUI **Install / Repair** with pinned uv, managed Python, automatic interpreter selection, isolated engine/backend profiles, model preparation and actual device verification. Manual setup commands and Python PATH configuration are no longer part of the normal workflow.
- Add AMD Radeon ROCm profiles for Windows/Linux, plus explicit CPU/CUDA/MPS selection. Report the actual backend, HIP version, GPU and FFT placement. Refuse silent CPU substitution for a requested accelerator.
- Separate FFT from neural processing where required by accelerator complex-FFT support. Preserve the original model calculations and disclose CPU transforms.
- Add an explicitly versioned AudioSR inference compatibility distribution with normal dependency validation. Remove unused CLAP/EMA/conditioning-synthesis allocations while preserving active weights; verify conditioning encoder equivalence against the official checkpoint.
- Persist environment selections, discover older installations, repair interrupted managed environments and terminate the installer’s owned process tree on cancellation.
- Add real default-setting AudioSR/UniverSR FullBand and HighBand tests. Release CI now requires packaged managed installation and real inference for all four engines on both Windows and Linux. Add a separate manual real-Radeon hardware workflow.
- Keep full-band fusion experimental. Technical test success does not establish perceptual improvement or physical Radeon execution; see the versioned validation report.

## 0.1.0 — 2026-12-11

Initial Rust desktop and CLI, original-preserving residual fusion, local model
adapters, research documentation, three-platform builds and gated publication.
See [the original validation record](docs/validation.md).
