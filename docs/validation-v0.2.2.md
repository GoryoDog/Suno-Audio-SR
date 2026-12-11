# v0.2.2 — AudioSR候補の高域ノイズを生む条件スケールの修正

## 対象と原因

v0.2.0 / v0.2.1のAudioSRには、推論が正常終了しても候補の内容を大きく壊す読み込み不具合がありました。CPUでも再現するため、RadeonのドライバーやFlash Attention警告だけを原因とするものではありません。

公式AudioSR 0.0.7の `LatentDiffusion` は `scale_factor` を登録済みbufferにし、`DiffusionWrapper.scale_factor` に同じTensorへの通常の属性参照を保存します。後者はUNetへ渡す条件潜在特徴量に実際に掛けられます。

```python
self.register_buffer("scale_factor", torch.tensor(scale_factor))
self.model.scale_factor = self.scale_factor
# DiffusionWrapper.forward:
cond = cond * self.scale_factor
```

公式の通常の `load_state_dict` は既存Tensorへ値をコピーします。アプリが省メモリのため採用した `assign=True` は登録済みbufferを置き換えるため、通常属性の参照が取り残されていました。必須の重みキーがすべて読み込めても、この参照切れは検出されません。

| 項目 | v0.2.0 / v0.2.1 | v0.2.2 |
|---|---:|---:|
| 公式checkpointの潜在スケール | 0.3342401385307312 | 0.3342401385307312 |
| 条件入力に使われるスケール | 1.0 | 0.3342401385307312 |
| 条件入力と復号側が同じTensorを参照 | false | true |

旧版の条件特徴量は、意図する値の約2.992倍になっていました。これはモデル内部のVAE潜在表現の倍率です。GUIのMonitor音量やCFG guidanceは変更対象ではありません。

## 修正

`engines/audiosr_memory.py` の `bind_conditioning_scale` を、checkpointのassign loadと `.to(device)` の**両方が終わった後**に呼びます。デバイス・dtype変換もbufferを置き換える場合があるため、この順序で参照を接続し直します。

スケールがscalarの浮動小数Tensorであり、有限・正数で、UNetと同じdevice/dtypeであることを検査します。生成記録にはロード直後の値と共有参照の状態を残します。

- `latent_scale_factor`
- `conditioning_scale_factor`
- `conditioning_scale_shared_reference`

モデル重み、DDIM 50 steps、guidance 3.5、元の `model.*` の使用は変えていません。公式経路では `ema_scope` が無効なので、EMAへの差し替えも行っていません。既存の互換wheel `audiosr==0.0.7+sonora.4` を引き続き使います。

## AI candidateの保存

**Restoration candidate → Export AI candidate** を追加しました。Render前から、現在の候補を32-bit float WAVと同名JSONに保存できます。保存先はダイアログで選択します。

候補PCMに融合、DC除去、ピーク調整、RMS合わせ、Monitorゲインを加えません。JSONにはPCMハッシュ、生成設定、モデルrevision/ハッシュ、実backend・Torch/HIP・GPU・FFT配置、候補診断を残します。既存のWAVまたはJSONがあれば保存を拒否します。

v0.2.1までの生成候補WAVは一時ファイルで、読み込み後に削除されました。画面の **AI candidate** はメモリ上の音声を再生します。従来の **Export WAV + report** はRender後の結果を保存する機能です。

## 追加した信号診断と検証

### 実際の条件入力を検査

`engines/tests/test_audiosr_scale.py` は実upstreamの小型 `LatentDiffusion` / `DiffusionWrapper` / UNetを構築し、UNetへ渡る入力を捕捉します。

1. 通常のcopy loadで条件に正しいスケールが掛かることを確認。
2. 従来のassign loadで条件が初期値のままになることを再現。
3. 修正版が通常copy loadとbit単位で同じ条件入力になることを確認。
4. 実際のアダプター初期化と、bufferのdtype変換後の再接続も検査。

既存の条件Encoder同値性試験と合わせた4件は、AudioSRの実環境を使うLinux・Windows・Windows AMD wheelのジョブで必ず実行します。この段階でのskipは失敗です。軽量の3 OS試験でoptional依存がなくskipすることとは区別します。

### 実checkpointの50ステップ比較

`scripts/test_audiosr_equivalence.py` は公開可能な合成音だけを使い、別々の新規プロセスで次の3通りを実行します。

- 修正版のassign load。
- 修正用の接続関数を呼ばず、active architectureを別途構築して公式と同じ `assign=False` で読み込む参照系。
- 条件スケールだけを1.0へ戻す不具合の再現系。

全て同じseed 42、通常50 DDIM stepsです。upstreamの初回batchフラグは後続batchで乱数消費を変えるため、新規プロセスと初回状態を使って揃えます。修正版と参照系には厳しいサンプル誤差上限を設け、不具合再現系とは十分な差があることを求めます。モデルは順次解放し、複数の大きなモデルを同時に保持しません。

参照系も未使用CLAP/EMA/条件VAE合成部を省いた同じactive architectureです。この試験は**重み読み込み方式の同値性**を調べます。公式CLIのあらゆる挙動との同一性、聴感上の優位性、GPU実行の証明ではありません。LinuxのAudioSR実モデルjobを公開の必須条件にしています。

### 候補のスペクトル診断

従来の有限値・尺・チャンネル・非無音・非同一性の検査は、音楽成分が少し残る大量の高域ノイズでも合格しました。低域だけの相関も、この異常を判定できません。

追加診断では最大128個、各4096サンプルの窓からMidスペクトルを逐次測定し、帯域別パワーと極端なスペクトル変化を記録します。全曲の巨大なFFT/STFTを作らず、メモリ使用量を抑えます。

AudioSR / UniverSRでは、ほぼ無音、極端な高域支配、大きな入力帯域内の形状変化をTask logへ警告します。Apollo / MPASCNetでは数値の記録だけを行い、このSR用の判定に合格したとは表示しません。警告で原音へ置き換えたり、成功したように見せるfallbackは行いません。

CIは既知の合成SR音について、これらの異常がないことを要求します。微量の原音に大量の高域ノイズを足した負例、2〜6 kHzの異常増大、無音などを検出するテストも含みます。共通ゲインだけの変更や適度な高域追加は拒否しません。

この診断は聴感の採点ではありません。AudioSRは内部でもcutoffを推定するため、指定cutoff以下の完全保存を仮定しません。窓間の短い異常、位相、局所タイミング、声・楽器の質、好みは判定できません。

## 更新手順

1. v0.2.2の配布ZIPを新しいフォルダーへ全て展開し、その `sonora-restore.exe` を起動します。exeだけでなく同梱 `engines` / `scripts` も必要です。
2. v0.2.1でAudioSR `.4` が導入済みなら、既存Python・AMDパッケージ・モデルをそのまま使って候補を生成し直せます。正常な準備完了状態では再導入は不要です。
3. v0.2.0の旧AudioSR wheelや導入未完了の状態なら、**AI engine setup → AudioSR → 利用するbackend → Install / Repair** を実行します。
4. 独自workerを指定していた場合は、詳細設定で **Use a custom worker script** を無効にして同梱workerを使います。
5. 候補を渡す場合は **Export AI candidate** でWAVとJSONを保存します。

PythonのPATH設定や重み削除は不要です。旧候補は読み込み不具合の影響を含むため、新しいworkerで再生成します。

## 検証結果の扱い

ローカルの実upstream回帰4件、Python engine suite 66件（65成功・任意Apollo重み試験1件skip）、Rust coreの14件は成功しました。 Python script suite 30件も成功しています。実checkpointの合成音比較では、修正版と独立copy-load参照の96,000サンプルがbit単位で一致しました（最大誤差0、RMSE 0）。不具合再現系とのRMSEは0.08808で、新しいスペクトル診断もこの再現系だけに警告を出しました。copy-load参照の実測ピークRSSは約4,960 MiBです。[ローカルの合成音比較JSON](../engines/validation/v0.2.2-audiosr-load-equivalence-cpu.json)を公開しています。配布物のWindows/macOS GUI、実AMD Windows wheel、管理Python自動導入、全4モデル×2 OSの最終結果は、この版のReleaseに紐づくActionsと保存するJSON証跡で確認します。

hosted CIのAMD wheel試験はCPU演算です。Radeon実機のGPU推論・ドライバー互換性・実際のオーディオデバイス再生を検証したとは扱いません。個別の楽曲は公開リポジトリ、CI artifact、Releaseへ含めません。

## 一次資料と固定対象

- [PyTorch 2.9 `load_state_dict` の仕様](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict)
- [PyTorch公式のassign読み込み解説](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html#using-load-state-dict-assign-true)
- [AudioSR公式ソース](https://github.com/haoheliu/versatile_audio_super_resolution)
- [固定wheelと互換変換の記録](../scripts/build_audiosr_compat.py): upstream SHA-256 `05794f995ab42458216eb302dd9768c1c1e535091ee54e9e09f69a60eaad96e2`
- [固定モデル登録](../engines/models.lock.json): `haoheliu/audiosr_basic` revision `74a47f49061a1e788e968cc43ad45c0b6243f37d`、重み SHA-256 `8a3506b9619ed32435ce2c115604750c7bddb5ad8502be7b1a3131bde878aa01`
