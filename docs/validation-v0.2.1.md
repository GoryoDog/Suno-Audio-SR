# v0.2.1 — Windows ROCm AudioSR ImportErrorの修正

> 追記: v0.2.2で、AudioSRの条件入力スケールが初期値のまま残り、候補が高域ノイズになる別の不具合を確認・修正しました。このページの「成功」はimport・実行・ファイル整合性の記録であり、候補の正常性を証明していません。[原因と追加した回帰検証](validation-v0.2.2.md)を参照してください。

## 公開・最終結果

**2026-12-11 16:12 JSTにv0.2.1を公開しました。** [Release](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.1) のsource commitは `0c59e5100b62f2b863fc1f945677958e43234ba5`。[CI run 48730805339](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48730805339) は **13ジョブすべて成功**です。

実際のWindows AMD wheel `torch 2.9.1+rocm7.2.1` / HIP `7.2.53211-158bd99533` で、分散処理が無効・`group`属性なしという条件を確認しました。同じ環境で元のAudioSRは報告されたImportErrorを再現し、修正版 `.4` はCLAP/`torch.distributed.nn`を読み込まずにimportできました。公式checkpointの50ステップ推論とRust FullBand/HighBandも **このAMD wheelのCPU演算で成功**しています。Radeon実機のGPU推論を示す結果ではありません。

- [通常8モデルの16件の導入・推論JSONと出所](../engines/validation/ci-v0.2.1/evidence-index.json)
- [Windows AMD wheelの再現・修正確認JSON](../engines/validation/ci-v0.2.1/windows-rocm-audiosr/audiosr-windows-rocm-import.json)
- [同wheelでの実checkpoint・FullBand/HighBand JSON](../engines/validation/ci-v0.2.1/windows-rocm-audiosr/audiosr-windows-rocm-cpu-fullband.json)
- [専用artifactのハッシュ・CRC・各JSONの出所](../engines/validation/ci-v0.2.1/windows-rocm-audiosr/provenance.json)
- [Release・13ジョブ・公開アーカイブの検証記録](release-validation-v0.2.1.json)

## 報告された問題と原因

v0.2.0のWindows ROCm環境では、AudioSR候補生成開始時に次の例外が発生しました。

```text
ImportError: cannot import name 'group' from 'torch.distributed'
```

固定ハッシュの上流AudioSR 0.0.7 wheelで確認した読み込み経路は、`audiosr.pipeline` → `ddpm` → encoder module → `audiosr.clap.open_clip` → CLAP loss → `torch.distributed.nn` です。PyTorch 2.9.1の `torch.distributed.nn.functional` は `group` と `ReduceOp` をimportします。WindowsのAMDビルドは分散学習を含まないため、通常のCPU版PyTorchでは通るimportが失敗します。

AudioSRのSonora推論経路はCLAP評価器を使用しませんが、v0.2.0の互換修正ではCLAPインスタンスの作成だけを省略し、先行importが残っていました。前回のCPU版CIは、このWindows HIPビルドの差を検証していませんでした。直前のFlash/Mem Efficient Attention警告を有効化する環境変数は、このImportErrorの修正方法ではありません。

## 変更

1. `audiosr==0.0.7+sonora.4` を生成。CLAP専用の `create_model` と `get_audio_features` だけを必要時の読み込みにします。6つのencoder class本体、生成器の演算、チェックポイントは変更しません。元wheelのSHA256確認、MITライセンス、差分provenance、wheel RECORDを保持します。
2. セットアップは `pip check` の後、モデル重み取得前にAudioSRの実推論入口をimportします。ファイルの存在や `find_spec`、GPU演算probeだけでは成功にしません。最終doctorも全準備済みエンジンの実importを確認します。
3. 旧AudioSRの成功記録をGUIで無効化し、Install / Repairを案内します。既存環境のprofile/folder名 `audiosrs3` はPython/Torchの互換性が同じため保持し、wheelだけを更新します。モデルは同じキャッシュでハッシュ検査し、合致する重みを再利用します。
4. worker例外の全tracebackをstderrへ記録します。stdoutは従来どおりJSON Linesです。

## 更新手順

1. 新しいReleaseのWindows ZIPを展開し、v0.2.1の `sonora-restore.exe` を起動。
2. **AI engine setup → AudioSR → AMD Radeon · ROCm → Install / Repair**。
3. 互換パッケージ更新、実import、実デバイス演算、モデル検査の完了後に候補生成を再実行。

PythonのPATH変更やsite-packagesの手編集は不要です。既存の環境・モデルを削除する必要もありません。独自に設定したカスタムPython/workerを使う場合は管理環境を選び直してください。

## ローカル回帰試験

- Python engine suite: 56件、55成功・準備済みApollo checkpointを要する1件skip。
- Script suite: 28件成功。
- 実依存環境: Python3.12、Torch2.9.1 CPU、互換AudioSR .4で `check-imports` 成功。依存パッケージ83件の整合性を確認。
- 旧import経路が分散処理のない隔離fixtureで同じ `group` ImportErrorとなり、修正後の推論importが成功することを確認。未対応CLAPを明示呼び出した場合は例外を隠しません。
- Rustの追加回帰試験: 旧成功記録・import未確認の記録では準備完了にせず、修復用のPython/モデルパスを保持。新wheelとimport検証済み記録だけを利用可能にします。

ここまでのローカル実行はLinux CPUです。Windows実ビルドとGPUを同一視しません。

## リリースCIの追加条件

3 OSのnative検証・8件の通常モデルCPU試験に加え、`windows_rocm_import` を公開の必須条件としました。この追加jobはWindows hosted runner上で、GUIと同じ固定されたAMD公式ROCm7.2.1 SDK/Torch wheelを導入します。

- 実際の `torch.distributed.is_available()` と `group` の欠落を確認。torchのモジュールを偽装しません。
- 別の新規プロセスで元の固定ハッシュAudioSR wheelを読み込み、今回のImportErrorを再現。
- 修正版AudioSRのimportが成功し、不要なCLAP／`torch.distributed.nn` を読み込まないことを確認。
- そのAMD版PyTorchの**CPU演算**で、公式checkpoint・既定50 DDIMステップ・Rust FullBand/HighBandの実出力まで検証。
- JSONレポートに実wheel、版、commit、実行デバイス、旧コードの失敗と修正後の成功を記録。

このjobは物理Radeonを持たないため、`physical_gpu_tested: false` と記録します。実機GPUの検証結果や、音質改善の評価として扱いません。AMD版のimport互換性を確かめる専用CI環境であり、通常のGUIでGPUがないのに準備完了にする例外は追加していません。

最終結果は [Actions](https://github.com/GoryoDog/Suno-Audio-SR/actions) と [v0.2.1 Release](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.1) の対応するcommit/runを参照してください。公開は13jobすべての成功が条件です。

## 一次資料

- [固定AudioSR wheelと変換・差分記録](../scripts/build_audiosr_compat.py)
- [AudioSR encoder module](https://github.com/haoheliu/versatile_audio_super_resolution/blob/main/audiosr/latent_diffusion/modules/encoders/modules.py)
- [AudioSR CLAP loss](https://github.com/haoheliu/versatile_audio_super_resolution/blob/main/audiosr/clap/open_clip/loss.py)
- [PyTorch 2.9.1 distributed functional](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/nn/functional.py)
- [AMD 7.2.1 Windows制限（Ryzen側の資料にdistributed非対応を明記）](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/limitations/limitationsryz.html)

Radeon側の同版制限ページの記載とRyzen側の記載を混同せず、実際のAMD Windows wheelを使う回帰試験でこのアプリの互換性を判断します。
