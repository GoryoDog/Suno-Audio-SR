# Changelog

## 0.2.5 — 2026-12-12

- Fix AudioSR preprocessing when its inferred bandwidth is below 1 kHz. The upstream full-Nyquist sentinel now means identity lowpass conditioning instead of an invalid digital IIR cutoff. Neural inference continues for non-silent low-frequency chunks.
- Preserve ordinary-input preprocessing, random-number consumption, pinned model weights and managed environments. Record the preprocessing policy and boundary handling in candidate provenance.
- Add actual-upstream boundary and equivalence regressions on Linux, Windows and the Windows AMD wheel, including a default-step real-checkpoint multichunk case with a low-frequency tail on Linux.
- Add explicit failed-only recovery across package updates. Verify completed older results and reference them without rewriting them; recompute incomplete tracks in a separate output directory. Keep strict normal resume checks.

## 0.2.4 — 2026-12-11

- Add a directory batch pipeline: Apollo candidate, conservative FullBand fusion, AudioSR candidate using the fused intermediate, then HighBand fusion. Keep both candidates, the intermediate and final WAVs with logs, settings and provenance.
- Add native managed-Python bootstrap for batch processing and a Windows PowerShell entry script. Reuse verified GUI runtime installation for both engines, without manual Python PATH or setup_engine commands.
- Support recursive WAV discovery, sequential model execution, resumable stages verified against input/configuration/tool/output hashes, and per-file error accounting. Preserve interrupted attempts and existing user outputs.
- Keep batch subprocess descendants within the owned cancellation tree, including nested native installers and their uv/pip processes.
- Add mandatory Linux and Windows real-checkpoint batch CI with two WAVs, intermediate-data checks, resume, stale-state rejection and Windows PowerShell execution. Retain all earlier model and AMD-wheel release gates.
- Preserve model checkpoints, backend profiles and AudioSR `0.0.7+sonora.4`. Batch completion is an execution result, not a perceptual-quality guarantee.

## 0.2.3 — 2026-12-11

- Audit all four pinned model adapters after the AudioSR conditioning-scale defect. Verify upstream source hashes and every AudioSR DDIM count from 1 through 200; no additional active stale tensor alias was found within the inspected paths.
- Restrict AudioSR to DDIM step counts its pinned scheduler executes exactly. Other counts could crash or silently execute a different number of steps. Preserve the default 50; reject unsupported saved settings before launching a worker, with an explicit GUI correction action.
- Match SR candidate cutoff controls to each model's actual contract, and reject invalid values before model imports or checkpoint verification. Keep fusion cutoff controls independent in purpose, preserving existing values until the user changes them.
- Remove inherited `PYTHONHOME` / `PYTHONPATH` from worker processes, matching setup isolation so inference cannot select different packages than the verified environment.
- Align mono candidates against the original Mid signal even for side-dominated stereo. Reject invented audible Mid when no original AC Mid exists, while preserving silence/DC and stereo Side.
- Detect truncated lossless input using declared container extents/frame counts instead of accepting a silently shortened waveform.
- Scale the Rust resampler's filter length with downsampling ratio to prevent strong folded aliases in large rate reductions. Preserve the same channel timing and bounded sample budget.
- Subtract each analysis window's DC before tapering, so DC leakage cannot dominate bandwidth/centroid diagnostics. Preserve source PCM and the independently reported DC values.
- Extend neural-device validation to registered buffers as well as parameters, while keeping disclosed CPU FFT transforms separate. Clarify AudioSR's peak-restoration policy without changing its generation or normalization equations.
- Retain AudioSR `0.0.7+sonora.4`, existing Python/backend profiles, and model checkpoint hashes. See [the audit, regressions and validation scope](docs/validation-v0.2.3.md).

## 0.2.2 — 2026-12-11

- Fix AudioSR's stale conditioning scale after memory-efficient checkpoint assignment. The loaded latent scale is `0.3342401385307312`, while the previous wrapper incorrectly retained `1.0`. Rebind the live tensor after both loading and device placement, and verify its value, device and dtype.
- Add actual upstream conditioning-input regressions against ordinary copying loads, including buffer conversion. Run them in the real managed AudioSR environments, including the Windows AMD wheel; release checks reject skipped regressions and mismatched live scales.
- Add **Export AI candidate** before rendering. Save the unchanged float32 candidate and a JSON report with PCM digest, generation provenance and actual runtime diagnostics; preserve existing-file protection.
- Record bounded-memory spectral diagnostics, with warnings for gross spectral shifts. Synthetic release fixtures additionally check for the corresponding failure modes. These checks do not establish perceptual improvement.
- Retain the existing managed Python/ROCm profiles and AudioSR `0.0.7+sonora.4` environment. The correction is in the bundled worker adapter; replacing weights or reinstalling matching dependencies is unnecessary.
- See [the defect and validation scope](docs/validation-v0.2.2.md). Earlier AudioSR execution-only evidence did not detect this candidate-quality failure.

## 0.2.1 — 2026-12-11

- Fix AudioSR startup on Windows ROCm builds without distributed training: defer the unused CLAP imports that otherwise request `torch.distributed.group`. The explicitly versioned compatibility wheel is now `0.0.7+sonora.4`; generative layers and checkpoint tensors are unchanged.
- Require actual inference-module imports during setup and Check engine, in addition to package presence and device operators. Report the complete traceback in the Task log when an import fails.
- Invalidate old AudioSR readiness evidence and show a GUI repair message. Install / Repair upgrades the compatible v0.2.0 environment in place, retaining its Python, matching AMD packages and model cache.
- Add a release gate using the real Windows AMD ROCm wheels on a hosted CPU runner: reproduce the original import error, verify the fixed import graph, and run default 50-step AudioSR plus Rust FullBand/HighBand integration. This validates the Windows HIP package without claiming physical GPU execution.
- Retain the eight existing real-model CPU jobs and three-platform native packages. See [the hotfix validation scope](docs/validation-v0.2.1.md).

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
