# Sonora Restore の使い方

## 1. GUIを起動する

GitHub ReleasesのOS別アーカイブを展開します。Windowsは `sonora-restore.exe`、Linux/macOSは `sonora-restore` がGUIです。`sonora` はCLIです。`engines`、`scripts`、`docs` は実行ファイルと同じ場所に置いてください。

アプリ単体で、読み込み、診断、外部候補との合成、試聴、WAV書き出しができます。AI推論を使うときは、以下のGUI操作で必要な環境を自動導入します。配布形式はポータブルアーカイブです。

## 2. まず原音を確認する

**Open source audio** から音源を読み込みます。ドラッグ＆ドロップも使えます。可能なら元サービスからWAV/FLACを取得してください。既存MP3しかない場合も読み込めますが、WAVへの変換だけで欠落情報が戻るわけではありません。

初期状態は **Bypass**。原音のSample peak、RMS、左右相関、帯域の目安を表示します。帯域の数値は99.5%パワーロールオフで、コーデックのカットオフを検出した値ではありません。低い値だけを根拠に高域生成を始めないでください。

初期版のメモリー上限は、入出力とも合計5,000万サンプルです（48 kHzステレオで約8分40秒、44.1 kHzステレオで約9分27秒）。加えて60分の時間上限があります。上限を超える長尺音源や高サンプルレート音源は先に区間を分けてください。高域モードで48 kHzへ変換した後のサイズにも上限が適用されます。

## 3. GUIからAI環境を準備する

1. **Engine** で Apollo / MPASCNet / UniverSR / AudioSR を選びます。
2. **Compute backend** を選びます。Radeonは **AMD Radeon · ROCm**、CPUのみなら **CPU**、自動選択は **Auto · detect available device** です。
3. **Install / Repair** を押します。Pythonの取得、独立環境の作成、依存ライブラリの導入、モデルの取得、実際の演算検査まで進みます。進捗とエラーを画面で確認できます。
4. 完了すると使用するPythonの絶対パスとデバイスが自動で設定されます。**Generate AI candidate** が有効になってから候補を生成します。

事前のPythonインストール、PATH編集、PowerShellでの `setup_engine.py` 実行は不要です。エンジンとbackendを切り替えると対応する環境を探索し、設定を保存します。見つかった環境でも、実行前の検査を通るまでは使用可能としません。

**Auto** はハードウェアの検出結果から導入候補を選びます。AMD GPUを検出しただけでは利用可能と判定せず、HIP版PyTorchと実GPU上の演算を確認します。ROCmを明示したのに動かない場合は原因を表示して停止します。CPUを使う場合は自分でCPUを選び、**Install / Repair** を押してください。

### Radeonの前提

Windows版は **Windows 11 / x64 / AMDが対応を示すRadeon / 互換ドライバー** が必要です。v0.2の固定構成はROCm 7.2.1・PyTorch 2.9.1・Python 3.12です。AMDの同版手順が示すドライバーは26.2.2で、対応GPU表にはRX 9070、9070 XT、9060 XT、7900 XTXなどが含まれます。すべてのRadeonで動くという意味ではありません。ドライバーの導入・更新はOS側で行い、アプリはPython側のROCmランタイムと推論環境を用意します。[公式対応表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)、[導入仕様と制限](radeon-and-setup-ja.md)を確認してください。

複素STFT/ISTFTがGPUで使えない場合はFFTだけCPUへ分離します。画面にはニューラル推論のデバイスとFFTのデバイスを別々に表示します。AudioSRの前後処理はCPUです。GPUを検出したという表示だけでなく、**検証済みbackend、GPU名、FFT device** を確認できます。

### 初回の容量・時間

初回はインターネット接続が必要です。重みに加えPythonとPyTorch等の容量が必要で、RadeonのSDKも大容量です。AudioSR Basicは重みだけで約6.18GBあり、CPUでは時間とRAMを要します。まず短い抜粋で候補を比較してください。モデルの準備後、推論中はネットワークを使いません。

### 既存環境と詳細設定

v0.2.0のAudioSRで `torch.distributed.group` のImportErrorが出る場合は、v0.2.1以降のアプリを起動し、AudioSRと同じbackendを選んで **Install / Repair** を実行してください。互換パッケージを `0.0.7+sonora.4` に更新します。既存のPython・一致するAMDパッケージ・モデルキャッシュを使い、手動で環境を削除する必要はありません。環境フォルダー名の `audiosrs3` は互換性を保つため残り、導入済みwheelの版とは別です。更新前の準備完了表示は無効化し、実際の推論コードを読み込む検査を通してから再度利用可能になります。

**Engine environment · advanced** には、既に管理しているPython環境を指定する機能もあります。通常は変更不要です。v0.1から検出した環境も **Check engine** で確認してから使います。AudioSRはPython 3.12と専用の互換パッケージに移行したため、v0.2の **Install / Repair** で新しい専用環境を作ってください。

開発者向けには同じRust導入処理をヘッドレスでも実行できます。

```powershell
.\sonora-restore.exe --install-engine audiosr --backend rocm --json
```

`--bootstrap-only` はPython取得と導入計画までの検証専用です。モデルやGPU推論の準備完了にはなりません。`--no-prepare` を使った場合もモデル取得は別途必要です。通常のGUIのInstall / Repairはモデル取得まで行います。

## 4. 候補を作る

複数の処理を組み合わせる場合は、[推奨する処理順とGUIでの中間保存](processing-order-ja.md)を参照してください。基本は問題に合う1モデルから比較し、必要な場合だけ歪み修復→高域補完の順で追加します。

| 気になる問題 | 最初に比較するエンジン | 合成モード |
|---|---|---|
| 圧縮らしいざらつき・にじみ | Apollo。MPASCNetは時間整合に制約がある研究用比較候補 | Full-band fusion · experimental。実験モード、弱い合成から |
| 明確な高域欠落 | UniverSR、AudioSR | High-band fusion |
| DCや出力ヘッドルームだけ | AI不要 | Signal cleanup |
| 変更する理由がない | AI不要 | Bypass |

**Install / Repair** が完了したら **Generate AI candidate** で候補を作ります。詳細欄の **Check engine** は依存・モデル・実演算の検査です。曲全体の推論成功や音質改善を意味しません。**Download model** は既存環境向けのモデル取得だけを行います。画面を操作するスレッドと推論処理は分離されています。**Cancel** で現在のジョブを中止できます。

v0.2.3以降のAudioSRのstepsは、固定した公式スケジューラで正確に実行できる **1 / 2 / 4 / 5 / 8 / 10 / 20 / 25 / 40 / 50 / 100 / 125 / 200** から選びます。既定は50です。旧設定に49などの無効値が残っている場合は、警告の **Use 50 steps** または選択欄で修正します。黙って丸めた別の回数で実行することはありません。

候補生成の帯域は、AudioSRでは **2,000〜16,000Hz**、UniverSRでは **4,000 / 6,000 / 8,000 / 12,000Hz** です。融合用cutoffとは許可範囲が異なります。融合欄から変更した値がモデルの範囲外の場合、生成を止めて警告を表示し、**Use 12,000 Hz** から明示的に修正できます。詳細欄を開いただけで既存の融合設定を変更することはありません。

UniverSRの帯域設定は4/6/8/12 kHzです。たとえば内容の上限が8 kHzなら対応する8 kHz設定を使います。AudioSRの対象は2–16 kHzです。SRモデルにもFull-band合成を適用できますが、元のSR実装自体が低域を置き戻すため、Full-bandという選択だけで低中域の圧縮劣化を修復できるわけではありません。高域が十分ある音源を意図的に低域通過させてから生成する場合は、元の高域を捨てる意味があるかを必ず比較してください。

外部ツールで同じ曲を復元したWAVも **Import candidate** で候補として読み込めます。Bypassから読み込むと **High-band fusion** に切り替わるため、Apolloの全帯域候補では **Full-band fusion · experimental** を明示的に選択してください。長さが大きく異なる曲、編集で構成やテンポを変えた曲、別のマスタリングで時間軸が伸縮した曲の自動位置合わせは対象外です。

## 5. 差分の量を決める

**Repair amount** は `0.25`（25%）、**Residual energy limit** は−12 dBから始めます。これらは推奨する開始値で、どの曲でも最良となる値ではありません。全帯域モードでは候補の声や定位が変わる場合があります。高域モードでも追加Midによって広がりの感じ方は変わります。

高域モードは **Protected-band boundary** 以下の成分を保護し、**Transition width** の幅で滑らかに変化させます。既定の移行幅は2 kHzです。両設定値の合計は出力ナイキスト周波数より低く設定します。

**Remove DC offset** と **Output headroom ceiling** は独立した出力調整です。**Repair amount** を0にしても、これらや再サンプリングは動作する場合があります。完全に原音へ戻すときはBypassを選びます。

設定後に **Render comparison** を押します。設定を変更したら再度 **Render comparison** を実行します。古い設定で生成した出力を新設定の結果として書き出さないよう、設定変更時は書き出しを無効にします。

## 6. 比較試聴する

**Play** で再生し、**A · Original**（原音）、**B · Restored**（処理結果）、**AI candidate**（候補そのもの）、**Difference** を切り替えます。再生位置を保った切り替えと波形クリックによるシークを使い、同じ箇所を比較します。**RMS match A / B** を有効にし、音が大きくなったことを改善と取り違えないようにします。ただしRMSはLUFSとは異なります。

特に次を確認します。

- 歌声の子音、息、ビブラート、言葉が変わっていないか。
- シンバルが増えただけで耳障りになっていないか。
- キック・スネアのアタックと低音が弱くなっていないか。
- 残響の切れ、チャンク境界のクリック、左右の揺れがないか。
- Differenceに主旋律や重要なアタックが大量に出ていないか。

差分が大きいことは、良くなった証拠ではありません。違いが分からない、あるいは原音の方が自然ならBypassを採用します。厳密な盲検比較は [evaluation.md](evaluation.md) の手順を使ってください。

## 7. 書き出す

### AI candidateそのものを保存する

候補の生成または読み込みが完了したら、**Restoration candidate** 欄の **Export AI candidate** で保存先を選べます。**Render comparison** を実行する前でも使えます。同じ名前の32-bit float WAVとJSON生成レポートを保存します。AI候補のサンプル、チャンネル数、サンプルレートをそのまま保存し、合成、RMS音量合わせ、Monitor音量、DC除去、出力ピーク調整は適用しません。

候補はアプリのメモリー上に保持されます。推論用の一時WAVは推論ジョブ終了時に削除されるため、アプリを閉じる前にこのボタンで保存してください。候補を再生成したり別の原音を開いたりすると、以前の候補は置き換わります。候補がノイズになった場合などは、保存した候補WAVと同じstemのJSONを使って調査できます。生成した候補のJSONにはモデルの由来と実行時のbackend・PyTorch/HIP・GPU情報も記録します。外部から取り込んだ候補については、不明な生成情報を作り足しません。

AudioSR / UniverSRでは、極端な高域支配や入力帯域内の大きなスペクトル変化を検出するとTask logに警告を出し、JSONの `candidate_diagnostics` に帯域別パワーと判定理由を残します。生成した候補は警告がある場合もそのまま保存できます。この診断は曲から選んだ区間の数値検査です。警告がないことだけで音質改善や全区間の正常性を判断せず、候補そのものを試聴してください。

### 合成後の結果を保存する

**Export WAV + report** で新しいファイル名を指定します。32-bit float WAVとJSONが保存されます。GUIのJSONは同じstemの `.json`、CLIは既定で `.report.json` です。原音や既存ファイルは上書きしません。

JSONには設定、入出力の診断、共通時間差、ゲイン、PCMハッシュ、警告を記録します。GUIでAI候補を生成した場合は、モデル・revision・チェックサム等の由来も記録します。入力音声・モデル重みをGitHubへ公開する操作はアプリにありません。

## トラブル時

| 表示・状況 | 対応 |
|---|---|
| Model not prepared | 選択エンジンでInstall / Repairを実行する |
| hash mismatch | エラーに示された破損キャッシュを退避し、Download modelで再取得する。チェックサム検査は無効にしない |
| Python import error | 選択エンジンでInstall / Repairを再実行。手動環境を使う場合だけ詳細欄のPythonを確認 |
| ROCm / GPU probe failed | GPU名、ドライバー、対応表、画面の失敗した演算を確認。CPUを使う場合はCompute backendをCPUへ明示変更 |
| ダウンロード失敗・中止 | ネットワークと空き容量を確認してInstall / Repairを再実行 |
| 候補の長さ/相関エラー | 同じ音源か、外部モデルが余分な末尾を付けたかを確認。テンポ変更は対象外 |
| メモリー不足、非常に遅い | CPUの短い抜粋でApolloを試す。全曲の同時多重実行を避ける |
| Audio output unavailable | OSの出力デバイスを確認。解析・書き出しは再生デバイスなしでも利用可能 |
| Existing file | 出力WAVとJSONの両方で新しい名前を選ぶ |
