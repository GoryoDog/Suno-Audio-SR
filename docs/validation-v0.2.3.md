# v0.2.3 — 追加の音声破損・状態不整合監査

監査日: 2026年12月11日 JST。基準は `d32bb26ea53b5010e0869b59d8984e81dbc58f24`（v0.2.2公開後の検証記録）です。

## 結論と修正範囲

AudioSRで発生した「正常終了するが候補が壊れる」不具合を受け、4モデルの状態・読み込み・前後処理、Python起動、音声デコード、レート変換、融合、GUIの設定と非同期処理を追加監査しました。**7系統の不具合・設定不整合を具体例で確認し、修正しました。** 既知のAudioSRスケール参照以外に、同種のactive Tensor参照切れは検査した経路では見つかりませんでした。

| 対象 | 再現した旧挙動 | v0.2.3の変更 |
|---|---|---|
| AudioSRのsteps | 49指定で50、99指定で100を実行。3・9・101などはIndexError | 実際の公式スケジューラで正確に動く13候補に制限。既定50を維持 |
| SRのcutoff設定 | GUIがAudioSRの16kHz超、UniverSRの5kHzなど実行できない値を許可 | モデル別の選択範囲と早期検査。既存の融合設定は明示操作まで保持 |
| Python環境 | 導入時は除去するPYTHONHOME/PYTHONPATHを推論時だけ継承 | 全worker起動で除去し、選択したPython環境と検査環境を揃える |
| mono Midの位置合わせ | Sideが強い原音だけをLeftへ切り替え、正しいMid候補を拒否 | mono候補は原音Midと比較。両方stereoのときだけLeft比較へ移行 |
| 途中切れの入力 | 24,000 framesのWAVを切断すると23,500 framesの正常音声として受理 | 正確な宣言フレーム数／コンテナ範囲をデコード結果・実ファイル長と照合 |
| 大きなレート低下 | 192kHz→8kHzで除去すべき6kHz音が2kHzへ強く折り返す | 変換比に応じてフィルターを長くし、阻止帯域を確保 |
| DCを含むスペクトル診断 | DC 0.4だけでも帯域・重心を11.71875Hzと表示 | 窓ごとのDCを窓掛け前に除外。原音PCMとDC測定自体は維持 |

新しいモデル・学習済み重み・生成式への変更はありません。AudioSRの互換wheelは `0.0.7+sonora.4` のまま、通常の50 stepsとguidance 3.5も維持しています。Rustのダウンサンプリング結果は、フィルター変更により旧版とサンプル値が異なる場合があります。

## 1. モデルの状態と推論契約

[モデル別の監査説明](model-state-audit-v0.2.3.md)と[機械可読の記録](../engines/validation/audit-v0.2.3/model-state-audit.json)に、原典と確認範囲を保存しています。

AudioSR以外の3アダプターは通常のcopy loadを使います。ApolloのRoPE、UniverSRの位置埋め込み・STFT windowなどの登録状態を、固定したソースと照合しました。MPASCNet・Apollo・UniverSRのソース・設定等28ファイルはサイズとSHA-256を照合済みです。AudioSRは小型の実active architectureを構築してTensor属性を調べ、既知のscale参照が再接続されることを確認しました。

### DDIMの全200候補を実行

公式AudioSRのスケジューラは `1000 // steps` を間隔として時刻列を作ります。実際の公式関数へ1〜200を渡すと、13件だけが指定どおり、16件は範囲外添字、171件は指定と異なる件数でした。許可値は次のとおりです。

`1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200`

GUI、worker、直接adapterを呼ぶ場合の全てで検査します。無効な保存済みstepsは黙って変更せず、警告と **Use 50 steps** を表示し、修正するまで生成を開始しません。新しい回帰は許可リストを自己確認するだけでなく、公式関数から求めた有効集合と一致すること、実際の失敗・件数ずれの負例を検査します。

SRの候補生成cutoffはAudioSRの2,000〜16,000Hz、UniverSRの4,000／6,000／8,000／12,000Hzです。モデルのimportや巨大な重み検査より前に不正値を拒否します。融合用cutoffは別の用途を持つため、詳細欄を開いただけで既存値をクランプしないことも実eguiの描画で回帰検査します。

### 配置検査の補強と、変更しなかった処理

neural moduleの配置検査はparameterだけでなく登録bufferも確認し、CUDA/HIPでは明示したGPU indexも照合します。別途CPUへ配置するFFT transformはneural moduleと分離して扱います。この補強は、他モデルに実際のbuffer誤配置が見つかったという主張ではありません。未登録の通常Tensor属性には、AudioSRのようなモデル固有の参照検査が必要です。

UniverSRではTensorの実レート48kHzと、`cutoff * 2` の実効帯域が区別され、公式の帯域制限処理へ渡ることを確認しました。AudioSRの条件VAE省メモリ化、EMAを使わない既存経路、float出力も照合しています。

AudioSRの出力も公式処理でpeak 0.5へ正規化されるため、adapter末尾の係数は入力peakの大きさへ戻す処理です。入力正規化の厳密な逆変換ではありません。誤解を招いたコメントと生成記録を改め、数式自体は変更していません。既知のチャンクごとの局所音量変化を、別の状態バグとして断定していません。

## 2. 検査したPythonと、推論で使うPythonの一致

導入用コマンドは `PYTHONHOME`／`PYTHONPATH` を除去していましたが、推論・doctor・prepare用コマンドは継承していました。外部のモジュール探索先があると、選択済み環境とは別のパッケージを読み込めます。誤ったPython homeでは起動自体も失敗します。

workerも導入時と同じ扱いに統一しました。新しいRust回帰では独立した親テストプロセスに異なるPython homeと追加モジュール探索先を設定し、本番のworker起動処理から実Pythonを実行します。対照例では外部のテストモジュールを読み込めることを確認し、修正経路では読み込まないことを求めます。テスト本体の環境を変更しないため並列試験とは競合しません。

## 3. 信号経路の実測

[信号監査JSON](../engines/validation/audit-v0.2.3/signal-integrity-audit.json)には、合成信号の条件、旧挙動、修正、測定値、変更ファイルのSHA-256を保存しています。旧挙動に使った手元のCLIは0.2.1表記ですが、coreがv0.2.2と同一であることをGitの差分で確認しています。

### Mid／Sideと位置合わせ

48kHzで、Midは997Hz・振幅0.001、Sideは1733Hz・振幅0.1としました。候補を原音の正確なmono Midにしても、旧処理はLeftと比較し、相関0.014として拒否しました。

修正後はFullBand／HighBandとも正確なMid候補が恒等処理となり、Sideを保持します。Midが存在しない原音には対応する無音候補を許し、無関係な可聴Midを追加する候補を拒否します。同一のDCだけの候補も誤拒否しません。

### 途中切れの音声

24,000 framesのfloat stereo WAVの末尾4,000 bytesを切ると、旧Rust／Python双方は23,500 framesとして成功しました。PythonではRF64とAIFFでも同様に再現しました。

Rustは、サンプル単位の正確な長さを持つPCM／FLACの宣言とデコード結果を照合します。PythonはRIFF／RIFX、RF64のds64、AIFF／AIFCのFORMと音声chunkの範囲も実ファイル長と比較します。通常の切断と外側の長さだけを合わせた切断を4コンテナで試し、計8負例を拒否し、完全な元ファイルのPCMはそのまま読めることを確認しました。

正確な長さを持たないストリームや全非可逆圧縮形式の切断検出を保証する変更ではありません。試した切断FLACは既存デコーダー自体が拒否しており、追加の短いFLAC decode結果の試験は境界契約のmock試験と区別しています。

### ダウンサンプリング

0.25秒・peak 0.3の合成単音を使い、出力の両端256サンプルを除外して測定しました。次の数値は指定した周波数の測定点であり、全帯域の最低減衰量を保証する値ではありません。

| 変換と入力周波数 | 旧版の減衰 | 修正後の減衰 |
|---|---:|---:|
| 192kHz→8kHz、6kHz音 | −11.75dB | −110.64dB |
| 96kHz→8kHz、6kHz音 | −25.96dB | −110.64dB |
| 192kHz→48kHz、30kHz音 | −59.05dB | −95.60dB |
| 48kHz→44.1kHz、23kHz音 | −77.89dB | −80.14dB |

固定64入力タップを、ダウンサンプル比に反比例した長さへ変更しました。1kHzの通過帯域、不要帯域の抑制、1フレーム・短尺・非整数比、DC、左右連動、メモリ上限を回帰検査します。同率・アップサンプルは従来のカーネルです。最大3,072 taps、係数約24MiBです。通常の48kHz変換すべてが破損していたという意味ではありません。

### DCを含む診断値

FFT後のDC binだけを消しても、Hann窓で隣接binへ広がった成分が残っていました。DC 0.4と振幅0.01の997Hz音を重ねた例では、旧帯域表示が11.71875Hzとなり、DCなしの1007.8125Hzから大きく外れました。

解析窓・チャンネルごとの平均を、窓掛け前に引くよう修正しました。純DCの帯域と重心は0になり、DCを足した音も元の帯域・重心と近い値になります。原音PCMや融合処理、独立したDC測定は変更しません。

## 4. 検証済み範囲と公開CI

ローカルではRust core 21件（従来14＋新規7）、coreのClippy、整形が成功しました。Python engine suiteは78件中77成功、任意のApollo公式重み比較1件skipです。script suiteは30件全て成功しました。[ローカルPython結果](../engines/validation/audit-v0.2.3/local-python-tests.json)を保存しています。実際のAudioSRパッケージで行うscale／encoder／schedule回帰は6件成功しています。

desktopにはPython起動環境、無効な保存済みsteps、共有cutoffを無断変更しないことの3回帰を追加しました。配布CIのWindows x64・Linux x64・macOS arm64で、新規3件を含むdesktop 23件とcore 21件がそれぞれ成功しました。意図的なsubprocess fixture 1件は単独実行対象から除外されています。[各OSの成功ログ行を保存した記録](../engines/validation/audit-v0.2.3/native-ci-tests.json)を参照できます。

候補とrender結果の生成時provenance、原音変更時の無効化、同時job制御、キャンセル時の子プロセス終了、raw書き出し、再生用ゲインとの分離、チャンクのcontext除去・重み正規化も確認し、追加の再現可能な破損は見つかりませんでした。

**未検出は無欠陥の保証ではありません。** この監査の合成信号試験はGPU実機や主観的な試聴を含みません。hosted CIのAMD wheelもCPU演算です。Radeonの実カーネル・ドライバー、実オーディオデバイス、全曲の局所的な位相・音色・継ぎ目・聴感の好ましさは、別に確認する必要があります。非公開の楽曲やその測定値は公開リポジトリへ含めていません。

## 5. 配布コミットのCIと公開確認

検証したソースは `2abbfa246b09a27c1d65ed5469c1a65588af0891`、[Actions run 48781282599](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48781282599)です。**ネイティブ3件、実モデル8件、Windows AMD wheel 1件、公開1件の全13ジョブが成功しました。**

| 必須検証 | 結果 |
|---|---|
| Windows x64 / Linux x64 / macOS arm64 | 各OSでcore 21件・desktop 23件、fmt・Clippy、worker/script試験、release build、管理Python bootstrap、CLI・headless GUI・パッケージ作成が成功 |
| Linux実GUI描画 | Xvfb上の実native renderer起動とPNG保存が成功 |
| Apollo / MPASCNet / AudioSR / UniverSR × Windows / Linux | 新規環境をGUIと共通のRuntimeManagerで導入し、固定checkpointのCPU候補生成とRust FullBand / HighBand、書き出しを実行。8件すべて成功 |
| AudioSRの実upstream回帰 | Linux、Windows、Windows AMD wheelで6件以上・skip 0。状態読み込み・条件encoder・正確なDDIM scheduleを検査 |
| Linux AudioSRの50-step比較 | 同じseedの修正版と独立copy-load参照の96,000 samplesがbit単位で一致。最大絶対誤差0、RMSE 0 |
| Windows AMD wheel | 実torch 2.9.1+rocm7.2.1で旧distributed import失敗を再現し、修正版import、実upstream回帰、50-step CPU推論、FullBand / HighBandが成功 |

Linux AudioSRのstale-scale負例は、参照に対する相対RMSEが `1.328386` となり、スペクトル異常の警告も出ました。[比較JSON](../engines/validation/ci-v0.2.3/model-fullband-audiosr-ubuntu-22.04/audiosr-load-equivalence.json)に実値を保存しています。修正版が通常のcopy-loadと一致することの検査であり、音楽全般の聴感を採点したものではありません。

[CI証跡index](../engines/validation/ci-v0.2.3/index.json)から、12 artifact ZIPの出自と22 JSONを確認できます。ZIPはGitHub APIのSHA-256 digest・サイズを照合し、JSONはWindows CRLFを含め元のbytesのまま保存しました。合成音の検証記録だけで、音源や重みを公開していません。モデル監査JSONの各ファイルhashはその収集時点のsnapshotです。最終配布コミットの実行根拠は、このCI記録と区別して保持しています。

### 公開アーカイブの確認

2026年12月11日 21:41:58 JST、[v0.2.3](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.3)を公開しました。tagが検証対象コミットを指すことを確認しています。

公開後の3 OSアーカイブと `SHA256SUMS` を実際に再ダウンロードし、GitHub asset digest、manifest、`BUILD_INFO.json` の版・commit・targetを照合しました。同梱の修正・回帰に関わるPython 13ファイルも配布ソースと照合し、Windowsの改行変換はLF正規化した内容の一致として別途記録しています。Windows PE x86_64、Linux ELF x86_64、macOS Mach-O arm64の実行形式も確認しました。

Windows ZIPは `7,482,433` bytes、SHA-256は次のとおりです。

`d41ae0162617f9e8b332c8c07ac39e8f0c93062ac83cb4e3baa409439afcd541`

詳細は [release-validation-v0.2.3.json](release-validation-v0.2.3.json) に保存しています。内部 `BUILD_INFO.json` はnative build段階の記録で、その後に実行されたモデル試験は別のCI JSONに記録されます。hosted AMD wheel試験はCPU演算であり、物理RadeonのGPU推論・driver互換性の実測としては扱いません。

## 更新手順

v0.2.3の配布アーカイブを新しいフォルダーへ全部展開し、そのアプリを起動してください。既存の管理Python、対応するbackend package、AudioSR `.4`、モデルキャッシュは再利用できます。exeだけの置き換えでは、Python側の修正が反映されません。独自workerを使っていた場合は更新するか、同梱workerへ戻してください。

stepsやcutoffの警告が出た場合は、表示された修正ボタンまたは選択欄から有効値を明示的に選びます。原音を保持したまま候補を再生成し、**Export AI candidate** で候補WAVと診断JSONを保存できます。
