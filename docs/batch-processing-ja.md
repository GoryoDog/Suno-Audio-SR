# フォルダー内のWAVをApollo→AudioSRで一括処理する

v0.2.4以降は、指定フォルダーのWAVを同じ設定で順番に処理できます。**Apollo候補 → 原音とのFull-band融合 → その融合結果をAudioSRへ入力 → High-band融合**の4段階です。両AI候補、中間WAV、最終WAVを保持します。

モデルの導入とPythonのパス解決は、GUIと同じRuntimeManagerを使用します。初回はPython、必要なパッケージとモデルを取得します。既存の対応する管理環境・モデルキャッシュは検査して再利用します。Pythonやsetup_engineの手動実行は不要です。

## Windows / Radeonでの実行例

配布ZIPを全て展開し、`sonora-restore.exe` があるフォルダーでPowerShellを開きます。次の入力・出力フォルダーを自分の場所へ変更してください。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\batch_restore.ps1 `
  -InputDir "D:\Suno\WAV" `
  -OutputDir "D:\Suno\Restored" `
  -Backend rocm `
  -Recursive
```

`-Recursive` を付けるとサブフォルダーも対象になります。付けない場合は指定フォルダー直下のWAVだけを処理します。`.WAV` など拡張子の大文字・小文字は区別しません。ファイルの順番は固定し、処理開始時の一覧を対象にします。

この `ExecutionPolicy` は起動したPowerShellプロセスだけに指定しています。システム全体の設定は変更しません。PowerShellスクリプトを使わず、次のnativeコマンドでも実行できます。

```powershell
.\sonora-restore.exe --batch-restore `
  --input-dir "D:\Suno\WAV" `
  --output-dir "D:\Suno\Restored" `
  --backend rocm --recursive | Out-Host
```

`rocm` は対応するRadeonとドライバーを使う明示指定です。GPU・演算の検査に失敗したときはエラーになり、黙ってCPUへ切り替えません。CPUを選ぶ場合は `cpu`、NVIDIAは `cuda`、自動判定は `auto` を指定します。対応条件は[導入ガイド](radeon-and-setup-ja.md)を参照してください。

## Linux / macOS

同じnative入口を使います。たとえばCPUを明示する場合は次のとおりです。

```bash
./sonora-restore --batch-restore \
  --input-dir "/path/to/Suno WAV" \
  --output-dir "/path/to/Restored" \
  --backend cpu --recursive
```

初回のPython取得もアプリが行います。対応するGPU backendを使う場合は、導入ガイドの条件に合わせて変更します。

## 保存されるファイル

たとえば入力が `Album/曲名.wav` の場合、出力側でも `Album/曲名.wav/` というサブフォルダーを作ります。入力名の拡張子をフォルダー名にも残すので、名前の取り違えを避けられます。

| 出力側の相対パス例 | 内容 |
|---|---|
| `Album/曲名.wav/manifest.json` | その曲の設定、入力・成果物hash、各段の完了状態、採用する実ファイルの場所 |
| `Album/曲名.wav/attempt-0001/01-apollo-candidate.wav` | 融合前のApollo候補 |
| `Album/曲名.wav/attempt-0001/02-apollo-fullband.wav` | 原音と弱く融合した中間結果。次のAudioSRへ渡す音声 |
| `Album/曲名.wav/attempt-0001/03-audiosr-candidate.wav` | 融合前のAudioSR候補 |
| `Album/曲名.wav/attempt-0001/04-final.wav` | Apollo融合結果とAudioSR候補をHigh-bandで融合した最終結果 |
| 各段の `.stdout.jsonl` / `.stderr.log` | 推論や処理のログ |
| 各段の `.result.json` / `.stage.json` / 融合の `.report.json` | 実行結果、由来、連結、融合設定と測定値 |
| `batch-state.json` | バッチ全体の設定・使用コード・エンジンの識別記録 |
| `batch-runs/<実行ID>/summary.json` | その実行の処理数、成功・失敗・再開スキップ、確認が必要な曲 |

中断後の再試行では `attempt-0002` などへ未完了段を保存します。既に完了した段は以前のattemptに残る場合があるため、**採用する成果物はmanifestとsummaryの参照先で確認**してください。未完了attemptのファイルを最終成功結果と扱いません。

## 設定

| nativeオプション | 既定値 | 意味 |
|---|---:|---|
| `--apollo-strength` | 0.25 | Apollo候補を全帯域で融合する量 |
| `--audiosr-strength` | 0.25 | AudioSR候補を高域で融合する量 |
| `--audiosr-steps` | 50 | AudioSRの通常DDIM steps |
| `--cutoff` | 12000 | AudioSR候補生成と高域融合に使う境界、Hz |
| `--transition` | 2000 | 高域融合の移行幅、Hz |
| `--residual-db` | −12 | 残差エネルギー上限、dB |
| `--ceiling-dbfs` | −1 | 左右共通のsample-peak上限、dBFS |
| `--threads` | 4 | 各モデルのCPU thread数 |
| `--seed` | 42 | 生成seed |
| `--remove-dc` | 無効 | 各融合段でDCを除去 |
| `--runtime-dir` | GUIと同じ管理先 | 管理Python環境の保存先を明示する場合 |
| `--model-dir` | 標準モデルキャッシュ | モデル保存先を明示する場合 |

設定例は開始点です。48 kHzのWAVだから12 kHz以上が欠けているとは限りません。既に自然な高域がある曲をSRで生成し直す必要があるかは、まず短い区間で比較してください。[処理順と比較の考え方](processing-order-ja.md)を参照できます。

モデルの同時実行は行いません。各段の子プロセスを終了してから次へ進むため、ApolloとAudioSRを同時にGPUへ常駐させません。各曲でモデルを読み込む時間は掛かります。

## 停止と再開

途中で止めるときはCtrl+Cを使います。アプリが起動した処理ツリーを終了します。再開するときは同じ入力・出力・処理設定へ `--resume`、PowerShellでは `-Resume` を追加します。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\batch_restore.ps1 `
  -InputDir "D:\Suno\WAV" `
  -OutputDir "D:\Suno\Restored" `
  -Backend rocm -Recursive -Resume
```

再開はファイルの存在だけでは判断しません。同じ配布フォルダー・入力先・設定を使い、入力、使用コード、管理環境、完了済み出力のhashを照合します。設定を変えて比較したい場合は、別の出力フォルダーを指定してください。入力や成果物が書き換わっている場合は、不一致を解決せずに成功扱いでスキップしません。

途中まで書かれた未完了の成果物は保持し、再試行を区別して記録します。処理中の音源や出力フォルダーを別アプリから編集しないでください。出力先を入力の配下に置いた場合も、出力側のWAVを次の入力として再帰的に取り込まないよう除外します。

## アプリ更新後に、失敗した曲だけを再処理する

v0.2.5以降は `-RetryFailedFrom`（nativeでは `--retry-failed-from`）で、以前の出力先を参照できます。**入力先・処理設定は以前と同じにし、新しい別の出力先を指定**します。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\batch_restore.ps1 `
  -InputDir "D:\Suno\WAV" `
  -OutputDir "D:\Suno\Restored-v025" `
  -RetryFailedFrom "D:\Suno\Restored" `
  -Backend rocm `
  -Recursive
```

旧出力のstate・各曲manifest・入力原本・完成済み各段の成果物・モデル情報を照合します。完成している曲は旧成果物を参照してスキップします。未完了の曲は、現行版のApollo候補生成から最終融合まで4段階を新出力へ再実行します。旧Apollo中間WAVを新コードの成果物として扱うことはありません。

旧出力先のファイルは保持します。全曲の最終成果物の場所は、新しい `batch-runs/<実行ID>/summary.json` の各曲の `final_output` を確認してください。完成済み曲は旧出力、今回修復した曲は新出力を指します。

この再処理をさらに中断・再開するときは、上のコマンドに `-Resume` を追加します。その場合も同じ `-RetryFailedFrom` と設定を指定します。旧出力のmanifestや音声が途中で変更されているときは、不一致を報告します。manifestやhashを手動で書き換える操作は不要です。

`-Resume` 単独は同じコード・設定での再開に使います。アプリを更新して使用コードが変わった場合は、上記の別出力先への再処理を使ってください。新しい設定で全曲を比較したい場合は、`-RetryFailedFrom` を付けずに別の出力先で通常実行します。

## エラーと品質確認

個別ファイルの処理に失敗した場合は記録を残し、既定では次のファイルへ進みます。一つでも失敗すれば全体の終了コードは成功になりません。最初の失敗で止める場合は `--fail-fast` を使います。環境やモデルの導入に失敗した場合は、その原因を解決してから再実行します。

対象WAVが0件のときもエラーになります。入力先と `--recursive` の有無を確認してください。この場合、モデルの導入・推論は始めません。

生成候補の診断・警告も保持します。バッチの完了は音質改善の判定ではありません。原音・Apollo融合結果・最終結果を同じ音量感で比較し、声、シンバル、アタック、定位に不自然さがないか確認してください。中間・最終WAVは32-bit floatで保存し、元のWAVを上書きしません。
