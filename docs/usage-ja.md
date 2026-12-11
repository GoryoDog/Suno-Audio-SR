# Sonora Restore の使い方

## 1. GUIを起動する

GitHub ReleasesのOS別アーカイブを展開します。Windowsは `sonora-restore.exe`、Linux/macOSは `sonora-restore` がGUIです。`sonora` はCLIです。`engines`、`scripts`、`docs` は実行ファイルと同じ場所に置いてください。

アプリ単体で、読み込み、診断、外部候補との合成、試聴、WAV書き出しができます。AI推論を使うときだけ、以下のPython環境を準備します。初期版は署名済みインストーラーではなくポータブルアーカイブです。

## 2. まず原音を確認する

**Open source audio** から音源を読み込みます。ドラッグ＆ドロップも使えます。可能なら元サービスからWAV/FLACを取得してください。既存MP3しかない場合も読み込めますが、WAVへの変換だけで欠落情報が戻るわけではありません。

初期状態は **Bypass**。原音のSample peak、RMS、左右相関、帯域の目安を表示します。帯域の数値は99.5%パワーロールオフで、コーデックのカットオフを検出した値ではありません。低い値だけを根拠に高域生成を始めないでください。

初期版のメモリー上限は、入出力とも合計5,000万サンプルです（48 kHzステレオで約8分40秒、44.1 kHzステレオで約9分27秒）。加えて60分の時間上限があります。上限を超える長尺音源や高サンプルレート音源は先に区間を分けてください。高域モードで48 kHzへ変換した後のサイズにも上限が適用されます。

## 3. AI環境を準備する

### Windows / CPU（AMD Radeon利用時の開始点もこちら）

Python3.11を用意し、展開フォルダーでPowerShellを開きます。

```powershell
py -3.11 scripts/setup_engine.py --engine apollo --prepare
```

標準ではユーザー用アプリデータ内に独立した環境を作ります。終わりに表示される `python.exe` のフルパスを、GUIの **Engine environment → Python executable** に設定します。**Device** は `cpu`。**Worker script** は配布フォルダーの `engines/worker.py` です。

ApolloとMPASCNetは同じrestoration環境を使います。MPASCNetを研究用に比較する場合は次を実行するか、GUIでMPASCNetを選び **Download model** を押します。MPASCNetでは区間ごとに時間ずれが変わる場合があり、現在の全曲共通の位置合わせでは補正しきれません。初期候補はApolloです。

```powershell
py -3.11 scripts/setup_engine.py --engine mpascnet --prepare
```

UniverSRとAudioSRは依存関係が異なるため別環境です。

```powershell
py -3.11 scripts/setup_engine.py --engine universr --prepare
py -3.11 scripts/setup_engine.py --engine audiosr --prepare
```

モデルを切り替えたら、それに対応するPython実行ファイルも選択してください。AudioSRは古いNumPy/Librosa条件があり、他エンジンの環境へ混ぜません。重みは大容量です。AudioSR Basicは約6.18GBで、初回ダウンロードとCPU推論に時間・メモリーが必要です。不要ならApolloだけから始められます。

### Linux / macOS

同じスクリプトをPython3.11で実行します。

```sh
python3.11 scripts/setup_engine.py --engine apollo --prepare
```

CPU環境を作る補助スクリプトです。CUDA/MPS用の依存構成は、該当機器で別途準備・検証してください。CUDAはNVIDIA向けです。GUIの候補にデバイス名があることを、すべてのモデル・GPUでの高速化保証と解釈しないでください。DirectML、ONNX、AMD/ROCmへの移植は初期版では実装していません。

### 実行前に計画だけ確認

```sh
python scripts/setup_engine.py --engine apollo --plan
```

`--plan` は変更しません。通常実行も、既存環境を削除しません。モデルは `--prepare` を付けるか、GUIのダウンロードボタンを押した場合だけ取得します。ソース・重みは固定revisionとSHA-256で照合されます。

## 4. 候補を作る

| 気になる問題 | 最初に比較するエンジン | 合成モード |
|---|---|---|
| 圧縮らしいざらつき・にじみ | Apollo。MPASCNetは時間整合に制約がある研究用比較候補 | Full-band fusion · experimental。実験モード、弱い合成から |
| 明確な高域欠落 | UniverSR、AudioSR | High-band fusion |
| DCや出力ヘッドルームだけ | AI不要 | Signal cleanup |
| 変更する理由がない | AI不要 | Bypass |

**Check engine** は準備状態の確認です。モデルで実際に推論できたことを意味しません。**Download model** で準備後、**Generate AI candidate** で候補を作ります。画面を操作するスレッドと推論処理は分離されています。**Cancel** で現在のジョブを中止できます。

UniverSRの帯域設定は4/6/8/12 kHzです。たとえば内容の上限が8 kHzなら対応する8 kHz設定を使います。AudioSRの対象は2–16 kHzです。高域が十分ある音源を意図的に低域通過させてから生成する場合は、元の高域を捨てる意味があるかを必ず比較してください。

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

**Export WAV + report** で新しいファイル名を指定します。32-bit float WAVとJSONが保存されます。GUIのJSONは同じstemの `.json`、CLIは既定で `.report.json` です。原音や既存ファイルは上書きしません。

JSONには設定、入出力の診断、共通時間差、ゲイン、PCMハッシュ、警告を記録します。GUIでAI候補を生成した場合は、モデル・revision・チェックサム等の由来も記録します。入力音声・モデル重みをGitHubへ公開する操作はアプリにありません。

## トラブル時

| 表示・状況 | 対応 |
|---|---|
| Model not prepared | 同じキャッシュを指定し、Download modelで取得する |
| hash mismatch | エラーに示された破損キャッシュを退避し、Download modelで再取得する。チェックサム検査は無効にしない |
| Python import error | 選択エンジンに対応する環境とPythonパスを確認。AudioSRは専用環境 |
| 候補の長さ/相関エラー | 同じ音源か、外部モデルが余分な末尾を付けたかを確認。テンポ変更は対象外 |
| メモリー不足、非常に遅い | CPUの短い抜粋でApolloを試す。全曲の同時多重実行を避ける |
| Audio output unavailable | OSの出力デバイスを確認。解析・書き出しは再生デバイスなしでも利用可能 |
| Existing file | 出力WAVとJSONの両方で新しい名前を選ぶ |
