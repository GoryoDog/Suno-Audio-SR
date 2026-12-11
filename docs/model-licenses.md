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
