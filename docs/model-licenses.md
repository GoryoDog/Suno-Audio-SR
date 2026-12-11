# Third-party model provenance and licenses

Reviewed 2026-12-11. The MIT license of Sonora Restore covers this repository's original code. It does not change the licenses of optional third-party source files or model weights. No model weights or upstream model code are vendored into the release archive; the explicit prepare operation retrieves reviewed files into a local cache.

| Engine | Official source | Code terms | Official weights | Weight terms |
|---|---|---|---|---|
| MPASCNet | [xinghour/MPASCNet](https://github.com/xinghour/MPASCNet) | Apache-2.0 | [Xinghour/MPASCNet](https://huggingface.co/Xinghour/MPASCNet) | CC BY 4.0 |
| Apollo | [JusperLee/Apollo](https://github.com/JusperLee/Apollo) | CC BY-SA 4.0 | [JusperLee/Apollo](https://huggingface.co/JusperLee/Apollo) | CC BY-SA 4.0 |
| UniverSR | [woongzip1/UniverSR](https://github.com/woongzip1/UniverSR) | MIT | [woongzip1/universr-audio](https://huggingface.co/woongzip1/universr-audio) | CC BY 4.0 |
| AudioSR Basic | [haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution), PyPI audiosr 0.0.7 | MIT | [haoheliu/audiosr_basic](https://huggingface.co/haoheliu/audiosr_basic) | Apache-2.0 model card |

The source repository, commit/package version, checkpoint repository, checkpoint revision, individual download URLs and SHA-256 values are recorded in [engines/models.lock.json](../engines/models.lock.json). The worker rejects missing/mismatched local files. Model attribution travels in the worker result and GUI-generated processing report. Redistribution of optional downloaded components must retain the appropriate notices and comply with their individual terms; this table is not a blanket relicensing of them.

## Research candidates not bundled

SonicMaster's own repository/model terms are separate from its Stable Audio Open VAE dependency. RESTORE's source is CC BY-NC 4.0. FlashSR's public availability alone did not establish an explicit redistribution license in the reviewed official source/checkpoint pages. SAGA-SR's reviewed public repository did not yet provide a complete inference+checkpoint release. These are reasons to keep them as documented research candidates, not silently bundled engines.

## Attribution

- Xinlong Deng, Yu Xia, Qiuqiang Kong, Yin Cao, Jie Jiang. *MPASCNet: Magnitude-Phase-Aware Adaptive Spectral Compression for Compressed Music Restoration.* 2026. [Paper](https://arxiv.org/abs/2610.16416).
- Kai Li, Yi Luo. *Apollo: Band-sequence Modeling for High-Quality Audio Restoration.* ICASSP 2025. [Paper](https://arxiv.org/abs/2409.08514).
- Woongjib Choi, Sangmin Lee, Hyungseob Lim, Hong-Goo Kang. *UniverSR: Unified and Versatile Audio Super-Resolution via Vocoder-Free Flow Matching.* ICASSP 2026. [Paper](https://arxiv.org/abs/2510.00771).
- Haohe Liu, Ke Chen, Qiao Tian, Wenwu Wang, Mark D. Plumbley. *AudioSR: Versatile Audio Super-resolution at Scale.* ICASSP 2024. [Paper](https://arxiv.org/abs/2309.07314).

Application dependencies retain their respective upstream licenses. Their exact versions are in Cargo.lock and the engine requirements files. This project is not affiliated with Suno, Udio, or the model authors.

## AudioSR inference compatibility package (v0.2)

The managed installer builds `audiosr==0.0.7+sonora.3` from the official 0.0.7 wheel after checking SHA-256 `05794f995ab42458216eb302dd9768c1c1e535091ee54e9e09f69a60eaad96e2`. It retains the MIT license, describes each changed file in `SONORA_COMPAT.json`, and generates a new wheel RECORD. The modified distribution is explicitly identified; it is not presented as the authors’ unmodified release. Its inference-only dependency metadata and changes are in [the builder](../scripts/build_audiosr_compat.py). Model weights remain separately downloaded under their original terms.

The bootstrap uses [Astral uv](https://github.com/astral-sh/uv) under its MIT/Apache-2.0 terms and its managed [python-build-standalone](https://github.com/astral-sh/python-build-standalone) distributions. Version, release revision, platform download hashes and sizes are recorded in [runtime-bootstrap.lock.json](../scripts/runtime-bootstrap.lock.json). Python distributions and bundled libraries retain their own notices. AMD ROCm/PyTorch dependencies are downloaded from AMD’s official release URLs into the user’s selected managed environment; the application’s MIT license does not relicense these components.
