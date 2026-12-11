# Radeon対応とGUI自動導入（v0.2）

## 日常の操作

エンジンと **Compute backend** を選び、**Install / Repair** を押します。PythonやPATHはアプリが管理し、モデルの取得と演算検査まで進めます。手動で `setup_engine.py` を実行する必要はありません。詳細な画面操作は [使い方](usage-ja.md) を参照してください。

導入ボタンを押した場合だけ必要な配布物を取得します。推論時は準備済みのローカルモデルを使います。OSのGPUドライバーは別途必要です。

## 固定した導入構成

| 構成 | Python | PyTorch | 配布元・前提 |
|---|---|---|---|
| Radeon / Windows x64 | 3.12.16 | 2.9.1 + ROCm 7.2.1 | AMD公式のWindows 11対応GPU・ドライバー |
| Radeon / Linux x64 | 3.12.16 | 2.9.1 + ROCm 7.2.1 | AMDのUbuntu 24.04向けCPython 3.12 wheel構成 |
| CPU / Apollo・MPASCNet・UniverSR | 3.11.18 | 2.8.0 | PyTorch公式CPU wheel（macOSは公式PyPI配布） |
| CPU / AudioSR | 3.12.16 | 2.9.1 | 専用AudioSR互換環境 |
| NVIDIA CUDA | 上記のモデル別版 | 上記のモデル別版 / cu128 | CUDA 12.8 wheelに対応するNVIDIAドライバー |
| Apple MPS | 上記のモデル別版 | 上記のモデル別版 | Apple Silicon / 対応macOS |

ROCm 7.2.1は導入経路を監査して固定した互換構成です。「調査時点の最新ROCm」という意味ではありません。AMDの文書には、より新しい統合SDK系列もあります。自動で最新版へ更新せず、動作条件と依存関係を確認した版を使います。

Windowsの固定構成はAMDが示す26.2.2ドライバーを基準とします。公式表の例はRX 9070 / 9070 XT / 9060 XT / 7900 XTX等です。製品名がRadeonであることだけでは対応を保証できません。実機名はアプリがOSから検出し、さらに実演算を確認します。

出典: [Windows導入手順](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html)、[Windows対応表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)、[Linux導入手順](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/native_linux/install-pytorch.html)、[PyTorch過去版](https://pytorch.org/get-started/previous-versions/)。各URLとwheel指定は `engines/backend_profiles.py` に記録しています。

## Pythonを自動解決する仕組み

1. Rustで固定版の公式uvを取得し、SHA-256とサイズを検証します。
2. uvが持つ配布表を使い、固定したmanaged Pythonをアプリ用ディレクトリに導入します。
3. Pythonの絶対パスを取得し、実際にアプリの管理ディレクトリ内にあることを確認します。
4. OS・GPU・選択エンジンから導入計画を作り、必要ならPython 3.11と3.12を切り替えます。
5. エンジン系統・backend・依存版ごとに分離したvenvを作り、固定PyTorchと推論依存を通常の依存解決付きで導入します。
6. `pip check`、実演算、モデルファイル検査を通してから準備完了を保存します。

uv自身の版・ハッシュ・Python版は [固定表](../scripts/runtime-bootstrap.lock.json) にあります。uvのPython配布はAstralのpython-build-standaloneです。[uv公式説明](https://docs.astral.sh/uv/guides/install-python/)を参照してください。アプリは既存のシステムPythonやPATHを変更しません。

Windowsの管理ルートは通常 `%LOCALAPPDATA%/SonoraRestore`、他OSは通常 `${XDG_DATA_HOME:-~/.local/share}/SonoraRestore` です。モデルは従来のモデルキャッシュを共用します。モデル保存先はGUI詳細欄、管理ランタイムの保存先はヘッドレスの `--runtime-dir` で変更できます。

中止した導入は所有マーカーを残し、再試行時に継続・補修できます。完了済みの対応環境でも依存検査を実施します。Sonoraの所有マーカーがない既存ディレクトリへは導入しません。旧版の既知の環境も検出できますが、管理環境は検査を通してから推論を有効にします。ユーザー管理のPythonは詳細設定で明示指定でき、推論開始時にもworkerがデバイスを検査します。

## GPUの判定

`torch.cuda.is_available()` だけでは合格にしません。AMDのHIP版とNVIDIAのCUDA版を区別し、実際に選択デバイス上で行列積・畳み込み・正規化・attention等を実行します。モデルに応じたGRUや乱数生成も確認します。推論モデルのパラメーター配置も検査します。

ROCmでもPyTorch内部の指定は `cuda:0` です。画面・JSONの `actual_device=rocm`、`torch_hip_version`、GPU名でAMD利用を識別できます。明示したROCm/CUDA/MPSが使えない場合、CPUへ置き換えて成功扱いにはしません。AutoでGPU候補がない場合は、CPU選択と理由を表示します。

### FFTとニューラル推論

複素FFTの対応状況はニューラルネットの演算と異なるため、STFT/ISTFTを別に試験します。GPUで使用できない場合はFFTをCPUへ分離し、ネットワークの重み・畳み込み等は選択したGPU上に保ちます。`fft_device` と理由を画面・レポートへ記録します。AudioSRは音声の条件付けと後処理をCPUで行います。

これは全処理をGPUで実行するという約束ではありません。ファイル読込、Rustの比較・合成・書出し、必要なFFTはCPUです。GPUの実使用が確認できる推論を提供するための設計です。

## AudioSRの互換処理

公式AudioSR 0.0.7は古いNumPy等を要求し、TorchAudio 2.9の音声読込変更とも衝突します。v0.2では公式wheelをハッシュ確認してから、`0.0.7+sonora.4` という別バージョンの推論用wheelを作ります。依存検査を無効にして元パッケージを無理に入れる方式ではありません。

- NumPy 1.26.4、librosa 0.10.2.post1等の依存と、動的importで必要なmatplotlibを宣言します。
- アプリが用意するfloat WAVをSoundFileで読み、TorchCodec/FFmpegへの不要な依存を避けます。
- 推論で参照されないCLAP評価モジュールを作らず、未使用のテキストtokenizerをimport時にダウンロードしません。
- 元の有効な `model.*` の重みを保持し、使われていないEMAコンテナーによる複製を省きます。EMA値への勝手な置換は行いません。
- 条件付けVAEの使わないdecoder/vocoderを構築せず、元のencoder/quant_convだけを保持します。公式重みで元実装とposterior mean/logvarが完全一致することを確認しました。
- checkpointをmmap/assignで読み、重みの同時複製を減らします。

生成器・VAE・vocoderの有効な推論重みは元のcheckpointです。変更ファイル、元wheelのハッシュ、新wheelのRECORD、ライセンスを保持します。[builder](../scripts/build_audiosr_compat.py)と [adapter](../engines/adapters.py) が実装の正本です。TorchAudioの変更は [2.9公式ドキュメント](https://docs.pytorch.org/audio/2.9.0/torchaudio.html) を参照してください。

## どこまで検証済みか

導入コード・依存解決・CPU実モデルのFull-band試験は [v0.2検証記録](validation-v0.2.0.md) を参照してください。開発ホストにはRadeonがなく、GPU実機の完走を示す結果はまだありません。CUDA/MPSもプロファイルとプローブの実装を、物理GPU試験の成功と混同しません。

実Radeon用の [Radeon hardware validation](../.github/workflows/radeon-validation.yml) は、`self-hosted, Windows/Linux, x64, amd-gpu` のrunnerで手動実行します。GUIと共通の自動導入から既定の実モデル推論、RustのFull-band/High-band書出しまでを通し、GPU名・HIP版・FFT配置と結果をJSONへ記録します。通常の利用にGitHub runnerは必要ありません。

Full-band試験は処理系の整合性を検査します。SRモデルが低中域の音色まで改善したという意味や、音楽の聴取評価の代わりにはなりません。

## v0.2.1のWindows AudioSR互換修正

v0.2.0で発生した `torch.distributed.group` のImportErrorは、推論に不要なCLAP評価コードの先行importが原因でした。v0.2.1はCLAP専用importを遅延化し、実importを導入検査に追加しています。新しいアプリの **Install / Repair** で既存環境を更新してください。環境名の `audiosrs3` は互換profileとして保持し、パッケージは `.4` に更新します。[原因・検証範囲・更新手順](validation-v0.2.1.md)を参照してください。
