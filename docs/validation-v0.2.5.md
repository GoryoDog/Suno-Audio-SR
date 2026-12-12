# v0.2.5 — AudioSRの低帯域区間の例外修正と失敗曲の再処理

## 何が起きていたか

AudioSR候補生成の途中で `ValueError: Digital filter critical frequencies must be 0 < Wn < 1` が発生し、候補WAVと最終WAVを確定できない問題を修正しました。Apollo候補とApollo融合まで完了していても、後続のAudioSRが低帯域の区間に入ると停止する経路でした。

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

公開は従来どおり、native 3 OS、実モデル4種類×2 OS、Windows AMD wheel、実batch 2 OS、公開処理の全15ジョブをgateにします。検証済みソース、最終CIと公開アーカイブの照合結果は、以下に記録しています。

hosted環境ではCPUで実モデルを処理します。物理RadeonのGPU kernel、ユーザーの全楽曲、実オーディオデバイス、主観的な音質改善を検証済みとは扱いません。ユーザーが提供した音源・ログ・manifest・個人のパスは公開packageや公開証跡に含めません。

## 配布物のnative 3 OSの実行結果

検証ソースは `e342b201f7eb817f590959496e52e0490b649002`、[Actions run 48946169298](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48946169298)です。3 OSともformat、Clippy、Rust／Pythonテスト、release build、管理Pythonの自動取得、CLI／headless GUI、配布アーカイブ作成が成功しました。

| 対象 | Rust core／desktop | Engine Python | Script Python |
|---|---|---|---|
| Windows x64 | 21／26成功 | 68成功・19 skip | 82成功・3 skip |
| Linux x64 | 21／26成功 | 68成功・19 skip | 85成功 |
| macOS arm64 | 21／26成功 | 68成功・19 skip | 84成功・1 skip |

engineの19 skipは、軽量native環境にモデル依存を入れていないための任意試験です。実AudioSRを使う15件の回帰は、別のモデル／AMDジョブでskipなしを必須にしています。scriptのOS別skipはUnix symlink、Unix signal／`/proc`などのプラットフォーム限定試験です。Rustのignored 2件は、親の終了処理テストが明示起動する子プロセス用fixtureです。

失敗曲再処理の新規8件は3 OSすべてで成功しました。Linuxでは通常画面とSetup画面の実native描画も行い、異なる1220×840のPNGを2枚生成しています。詳細なテスト名・skip理由・実ログの成功行を[native CI記録](../engines/validation/audiosr-boundary-v0.2.5/native-ci-tests.json)に保存しました。この記録はnativeジョブの結果であり、実checkpoint推論やリリース公開の完了は後続の記録で確認します。

## 配布物の実モデル・再処理の結果

同じrunのLinux配布物で、294,912 samples／6.144秒の後半境界fixtureを通常の50 steps×2チャンクで処理しました。実際のworkerとCLIはともに**0.2.5**です。通常のフィルター1回、境界での恒等conditioning 1回、境界の推定上限421.875 Hzを記録し、候補の完成まで127.512秒でした。CPU workerの観測RSS最大は約4,909 MiBです。

候補と入力MidのRMS差は `0.04455871810297811` で、有限かつ非無音のモデル出力です。FullBand／HighBandとも48 kHz・元の尺・stereoを維持しました。linked gainを考慮したSideの最大絶対誤差は、両融合とも `7.450580596923828e-09` でした。[実前処理・2チャンク実モデルの元JSON](../engines/validation/ci-v0.2.5/model-fullband-audiosr-ubuntu-22.04/audiosr-preprocessing.json)に記録しています。

既存の独立copy-load参照との通常50-step比較も、**最大絶対差0、RMSE 0、bit単位の一致**でした。意図的に古いconditioning scaleを残す負の対照はrelative RMSE約1.32839となり、比較器が違いを検出しています。今回の境界修正で、以前のscale修正が失われていないことも確認しました。[読み込み方式の比較JSON](../engines/validation/ci-v0.2.5/model-fullband-audiosr-ubuntu-22.04/audiosr-load-equivalence.json)を参照してください。

WindowsとLinuxの実batchは、各2入力について全4段階を完了しました。その完成結果を別のpackage pathから参照する再処理では、**追加の推論・融合0回、新しい再処理先のresumeも0回**でした。各OSで旧成果物47個のSHA・サイズ・mtimeがすべて不変でした。WindowsではPowerShell 5.1を使った同梱wrapper経由の実行です。

- [Windowsの実batch・再処理JSON](../engines/validation/ci-v0.2.5/model-batch-apollo-audiosr-windows-2022/batch-ci-evidence.json)
- [Linuxの実batch・再処理JSON](../engines/validation/ci-v0.2.5/model-batch-apollo-audiosr-ubuntu-22.04/batch-ci-evidence.json)

再処理の実モデル試験は、**完成した実成果物を参照する経路とpackageの移動**を検証しています。失敗曲だけ全4段を再実行する選別・拒否条件はsubprocessの契約試験で確認しています。実モデルの再処理試験を、旧版で失敗した実楽曲の再生成と同一の検証だとは扱いません。

## 最終CIと公開アーカイブの照合

上記source／runの**全15ジョブが成功**しました。3 OSのnative、Apollo／MPASCNet／AudioSR／UniverSRの各Windows・Linux実checkpoint、Windows AMD wheel、両OSの実batch、公開処理を含みます。

Windows AMD wheelの最終検証は、実際の `torch 2.9.1+rocm7.2.1`、HIP `7.2.53211-158bd99533` を使っています。元のdistributed import失敗を負の対照として確認し、修正版のimport、**実upstream 15件・skip 0**、9入力・4フィルター族・後半境界の前処理回帰、通常50-stepのCPU推論、FullBand／HighBandが成功しました。推論は754.406秒、通常の合成fixtureのspectral flagsは空、latent／conditioningの共有scaleは `0.3342401385307312` でした。

このAMD検証はCPUを明示指定したものです。物理Radeon上のkernel実行や、Radeonの管理環境全体を新規導入した実機検証として扱いません。[AMDのimport／実upstream記録](../engines/validation/ci-v0.2.5/windows-rocm-audiosr-regression/audiosr-windows-rocm-import.json)、[境界記録](../engines/validation/ci-v0.2.5/windows-rocm-audiosr-regression/audiosr-windows-rocm-preprocessing.json)、[CPU実モデル記録](../engines/validation/ci-v0.2.5/windows-rocm-audiosr-regression/audiosr-windows-rocm-cpu-fullband.json)を分けて保存しています。

[CI証跡index](../engines/validation/ci-v0.2.5/index.json)には、**14 artifact ZIP / 27個の元JSON**を収集しました。ZIPのAPI digest・サイズ・source／runを照合し、JSONのbytesを維持しています。14個のJSONはWindows由来のCRLFのままです。元JSON、index、gitattributesの計29 entryを `SHA256SUMS` で検査できます。音源やモデル重みは含めていません。

**2026年12月12日 16:41:41 JST**、[v0.2.5](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.5)を公開しました。tagは検証済みsource `e342b201f7eb817f590959496e52e0490b649002` を指します。

公開された3 OSのアーカイブと `SHA256SUMS` を再取得し、GitHub asset digest、manifest、`BUILD_INFO.json` のversion／source／targetを照合しました。各配布物の修正・回帰に関わる**24ファイル**を同じsourceと照合し、WindowsのCRLFはLF正規化した一致とbyte一致を区別して記録しています。Windows PE x86_64、Linux ELF x86_64、macOS Mach-O arm64の実行形式も一致しました。公開Linux CLIのSHA-256は、2チャンク実モデル試験が使用したCLIのhashとも一致しています。配布物に音声ファイルがないことも確認しました。

Windows ZIPは **7,829,167 bytes**、SHA-256は次のとおりです。

`6d982703c4b83eb38ffcbbdf8b93fa390df90099ee0767b2ae66f294d93a5767`

詳細は [release-validation-v0.2.5.json](release-validation-v0.2.5.json) に記録しています。アーカイブ内の `BUILD_INFO.json` はnative build段階の記録です。その後の実モデル・batch・境界検証と公開後の確認は、上記の独立した証跡を参照してください。
