# v0.2.5 — AudioSRの低帯域区間の例外修正と失敗曲の再処理

## 何が起きていたか

AudioSR候補生成の途中で `ValueError: Digital filter critical frequencies must be 0 < Wn < 1` が発生し、候補WAVと最終WAVを確定できない問題を修正します。Apollo候補とApollo融合まで完了していても、後続のAudioSRが低帯域の区間に入ると停止する経路でした。

固定版AudioSR 0.0.7の `lowpass_filtering_prepare_inference` は、STFTから推定した上限周波数が1 kHz未満の場合、追加ローパス処理を諦める意図でcutoffを24 kHzに置き換えます。処理レートは48 kHzなので、この値はNyquist周波数そのものです。デジタルIIR設計へ渡す正規化値は `24000 / (48000 / 2) = 1` となり、SciPyが要求する開区間 `0 < Wn < 1` から外れます。

この条件は無音だけでなく、非無音の低音主体の区間でも成立します。220 Hzの通常音量・微小音量、900 Hzの信号を実際の公式読込・正規化・STFTへ渡し、同じ例外を再現しました。GPU kernelを実行する前のCPU前処理で再現する問題です。AMDのattention／MIOpen警告自体を、この例外の原因とは扱いません。

参照実装は、固定された [AudioSR 0.0.7](https://pypi.org/project/audiosr/0.0.7/) の実インストールコードです。周波数の単位とNyquist正規化は [SciPyのellip仕様](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ellip.html) を参照してください。

## 修正の範囲

新しい `engines/audiosr_preprocessing.py` は、上記の既知の24 kHz指定だけを、**追加ローパスの恒等処理**として扱います。正規化された条件波形をコピーし、その後のAudioSRの拡散モデルとvocoderは通常どおり実行します。非無音の低帯域区間で原音を返してAI処理を成功扱いにする処理ではありません。

正常な上限周波数では公式ヘルパーをそのまま使用します。境界処理でも元と同じフィルター族の乱数選択を1回消費します。正常な4種類のIIRフィルターとパイプライン全体について、出力Tensor、尺、その他の返却値、NumPyの乱数状態が一致することを検証します。

独立した関数の依存束縛を使うため、インストール済みAudioSRのファイルやmoduleを変更しません。想定外の公式関数構造、不正なレート・形状、NaN／Inf、負のSTFT magnitudeは明示的に拒否します。モデル重み、AudioSR互換wheel、ROCm／CUDAなどの環境pin、通常の50 steps、既存のscale修正は変更していません。

workerのprovenanceに `lowpass_preprocessing` を追加しました。policy、正常フィルターの回数、境界の恒等処理の回数、境界で推定された周波数の最小／最大、乱数消費の維持、インストール済みmoduleの非変更を記録します。これにより、完成した候補でも今回の処理が何回使われたかを確認できます。

## アプリ更新後の再処理

`--retry-failed-from OLD_OUTPUT`、PowerShellでは `-RetryFailedFrom` を追加しました。入力と処理設定を維持し、別の新しい出力ディレクトリを指定します。

| 旧結果の状態 | 新しい処理 |
|---|---|
| 全4段階が完了し、入力・設定・由来・保存ファイルが検証に通る | 再推論せず、旧manifestと旧最終WAVをsummaryから参照 |
| 失敗・中断などで未完了 | 新しいpackageでApolloから全4段階を再実行し、新出力先へ保存 |
| 入力・設定・出力・由来の不一致、未知のschema／状態、manifest欠落 | 推論前に拒否して不一致を報告 |

旧出力のファイルとmanifestは書き換えません。旧版の完了済み曲を新しい版で生成した結果と表示したり、記録された使用コードのhashを書き換えたりしません。旧model registryと現行registryは同じ内容である必要があります。改行だけがLF／CRLFで異なる場合は、その2通りの正確なbytesのhashを照合します。

失敗曲については、古いApollo結果を新しい途中状態へ組み込まず、Apolloから再実行します。AudioSRの途中チャンクは確定済みの候補WAVとして保存されていないため、失敗した候補のチャンク途中から再開する機能ではありません。

同じpackage・設定での通常 `--resume` は、従来どおり厳密な使用コードの一致を求めます。新しい再処理先でさらに中断した場合は、同じ `--retry-failed-from` と `--resume` を併用できます。元の出力先のstateとmanifestの識別情報も維持している必要があります。具体的なコマンドは[一括処理ガイド](batch-processing-ja.md)に記載しています。

## 回帰検証

### 実upstreamと実モデルを分けた確認

前版の短い通常帯域fixtureでは、後続の区間だけが1 kHz未満になる条件を十分に検証できていませんでした。本版では次の検証を追加しています。

| 検証 | 対象と合格条件 |
|---|---|
| 実upstreamの9入力 | 無音、DC、220 Hz、微小220 Hz、900 Hz、4 kHz、広帯域、Nyquist付近、101 samplesの短片。旧処理の5件の例外と4件の成功を確認し、修正後は全9件で有限な条件波形を生成 |
| 正常処理との一致 | butter／cheby1／ellip／besselの全4種類、全パイプラインの返却値、乱数状態が一致 |
| 実チャンク分割の前処理 | 6.144秒の公開可能な合成信号。1チャンク目は正常、2チャンク目は旧処理で同じ例外。修正後は2チャンクとも成功 |
| 実checkpointの後半境界 | 同じ6.144秒を通常の50 steps×2チャンクで推論。正常処理1回・境界処理1回、無音や原音の単純コピーでない有限な候補、Rust FullBand／HighBand両方の完成を確認 |
| 不正条件の拒否 | 非finite値、不正なshape／rate／STFT、未知のupstream構造を拒否し、moduleの非変更も確認 |

実upstreamを使う境界試験はLinux、Windows、Windows AMD wheelの3環境に組み込んでいます。実checkpointの2チャンク追加試験はLinuxのAudioSRジョブで実行します。低帯域fixtureの診断値は保持しますが、狭帯域音への拡張が聴感上望ましいかを、この実行回帰だけで判定しません。既存の通常帯域fixtureに対するspectral診断のgateも維持しています。

### ローカルで得られた結果

| 検証 | 実行結果 |
|---|---|
| Python engine suite | 87件中86成功、任意のApollo重み比較1件skip |
| Python script suite | 85件成功、skip 0。このうちbatch coordinator 23件、batch CI検証器20件、追加preprocessing検証器12件 |
| 実AudioSR packageのstate回帰 | 既存6件と新規9件、合計15件成功・skip 0 |
| 実upstreamの境界／一致確認 | 9入力・4フィルター族・後半だけ失敗する2チャンクの前処理がすべて成功 |
| 実checkpointの後半境界 | 294,912 samples、50 steps×2、通常処理1回・境界処理1回。worker 238.99秒、観測worker RSS最大約4,468 MiB |
| native launcher | 実ソースを直接読むLinux harnessで引数転送2件成功、Clippy成功。repository Cargo.lockによる0.2.5 CLIビルドも成功 |
| 設定／構文 | Rust fmt、workflow YAML、6個の埋込Pythonブロックの構文確認が成功 |

実checkpointのローカル試験では、AudioSR候補を通常のモデルから生成し、その時点で存在した**0.2.1のローカルCLI**によるFullBand／HighBandも成功しました。記録の `rust_report.version` に実際の版を残しています。この古いCLIによる融合成功を0.2.5配布物の検証に代用せず、配布物の融合は後述のCIで改めて確認します。候補と入力MidのRMS差は約0.04456で、原音の単純なコピーではありません。

- [engine suite記録](../engines/validation/audiosr-boundary-v0.2.5/local-engine-tests.json)
- [script suite記録](../engines/validation/audiosr-boundary-v0.2.5/local-script-tests.json)
- [実前処理・実checkpoint記録](../engines/validation/audiosr-boundary-v0.2.5/local-preprocessing-real-model.json)
- [native／構文確認記録](../engines/validation/audiosr-boundary-v0.2.5/local-native-checks.json)

### 再処理と公開の確認

失敗曲の選別、設定／入力／旧結果の不一致拒否、中断後のresumeは、実subprocessと小さいfloat WAVによる制御試験で確認します。この代理モデルの制御試験を、AIの品質検証として扱いません。

WindowsとLinuxの既存実batch chainに、完成済み結果の再利用試験を追加しました。配布packageを別の場所へコピーして使用コードのpath identityを変え、別の新出力先で完成済み2曲を参照します。推論・融合0回、旧成果物のbytes／mtime不変、新出力先での追加resume成功を求めます。Windowsは同梱PowerShell wrapperを使います。この試験はpackageの移動を実際に検証するもので、旧版からの更新を装った版番号の改変は行いません。

公開は従来どおり、native 3 OS、実モデル4種類×2 OS、Windows AMD wheel、実batch 2 OS、公開処理の全15ジョブをgateにします。検証済みソース、最終CIと公開アーカイブの照合結果は、この文書へ追記します。

hosted環境ではCPUで実モデルを処理します。物理RadeonのGPU kernel、ユーザーの全楽曲、実オーディオデバイス、主観的な音質改善を検証済みとは扱いません。ユーザーが提供した音源・ログ・manifest・個人のパスは公開packageや公開証跡に含めません。
