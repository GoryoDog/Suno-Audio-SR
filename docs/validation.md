# 実行検証の記録

v0.1.0の履歴です。GUI自動導入・Radeon対応・4モデルのFull-band試験は [v0.2.0検証記録](validation-v0.2.0.md) を参照してください。

記録日: **2026年12月11日（日本時間）**。対象バージョン: **0.1.0**。

**最終公開まで完了**: [v0.1.0 Release](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.1.0) を **2026年12月11日 11:03:49 JST** に公開しました。[最終 CI run 48694370552](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552) の全 8 ジョブが成功しています。検証・公開対象は commit [`6a6291f79c7ca78ec8f1b98ad5b9ec3bab871221`](https://github.com/GoryoDog/Suno-Audio-SR/commit/6a6291f79c7ca78ec8f1b98ad5b9ec3bab871221) です。

この文書は、今回のローカル環境と GitHub Actions で実際に確認したことと、実装したもののまだ実行していない検証を区別します。**ビルド、合成信号のテスト、学習済みモデルの推論成功は、Suno/Udio の楽曲の音質改善を実証するものではありません。** 研究上の根拠は [論文調査](research-ja.md)、今後の音質評価方法は [評価手順](evaluation.md)、実装の指摘と修正は [コードレビュー](code-review.md)を参照してください。

## 1. ローカルで確認したこと（公開前の履歴）

| 対象 | 実際の結果 | 確認の範囲 |
|---|---|---|
| Rust core | **14 テスト成功** | Bypass、無音、モノラル候補の Side 保持、保護帯域、DC/共通ゲイン、遅延・ゲイン校正、共通 DC による誤一致の拒否、入出力などの回帰試験 |
| Rust desktop のテスト | **8 テスト成功、子プロセス用 fixture 1 件を通常実行から除外** | レイアウト構築、入出力、日本語 JSON 通信、所有する子プロセスの終了、既存出力の保護。除外 fixture は終了処理テストが明示的に起動する補助プロセスであり、未実装テストではない |
| Python worker | **19 テスト成功** | 入力・パラメーター検証、モデル情報・ハッシュ検証、出力保護、チャンク結合、Unicode JSON 通信など。これらのテストだけでは実重みの推論を保証しない |
| Rust release build | **成功** | この Linux 環境でのネイティブ実行ファイルの生成。Windows/macOS のビルド結果ではない |
| CLI `self-test` | **成功** | 合成信号を使うネイティブ処理の実行確認 |
| release GUI `--smoke-test` | **成功** | 表示・音声デバイスを使わず、実際の読込・処理・書出しを確認 |
| Rust fmt / Clippy | **成功** | workspace 全体の整形確認と `--all-targets --locked -- -D warnings` |
| MPASCNet の実推論 → Rust FullBand | **結合確認成功** | 実際のモデル出力を候補として読み込み、再サンプリング・融合・WAV 出力まで通した。詳細は第 3 節 |
| CI/CD 定義のローカル検査 | **成功** | YAML、各 Bash スクリプト、埋込み Python の構文確認。合成アーカイブによる release metadata の成功・拒否条件、タグ・手動・明示的な main リリースコミットの公開ゲート確認 |

Rust は `rust-toolchain.toml` の **1.100.1** を使用します。実行したテストの対象は、[core invariants](../crates/sonora-core/tests/invariants.rs)、desktop ソース内のテスト、[worker tests](../engines/tests/)にあります。上記は今回の実行結果であり、GitHub Actions の実行記録ではありません。

公開前には、ワークフローの構文、公開ゲート 12 条件、および合成アーカイブとイベントを使った metadata・コミットメッセージの 13 条件をローカルで確認しました。その後、公式重みの 4 ジョブ、キャンセルの除外、main の更新確認を公開条件へ追加し、実際の最終 CI でも検証しています。

現行のタグ／main リリースコミット経由の公開ゲートは、3 OS の `verify` と、Apollo／MPASCNet × Linux／Windows の **4 モデルジョブすべての成功**を要求します。手動公開でモデル試験を明示的に選ばない場合だけ、その skipped を許可します。キャンセルされた実行は公開せず、main 経由では公開直前のリモート main の SHA と実行対象 SHA の一致も確認します。先頭行が `release: v<package version>` と厳密に一致しない通常の main push は公開せず、新規タグを作る経路でも既存タグを上書きしません。

## 2. 実際の学習済みモデルによる推論

### 公開前のローカル CPU 試験

以下の 3 件は、模擬モデルではなく、公式の学習済み重みを用いた CPU 実行です。いずれも正弦波を組み合わせてフェードを付けた合成音で、利用者の楽曲は使用していません。記録には model/source revision、重み SHA-256、入出力 PCM SHA-256、seed、設定、環境を含めています。

共通の実行環境は **Linux x86_64、Python 3.12.16、PyTorch 2.8.0+cpu、NumPy 1.26.4、CPU 4 threads、seed 42** です。配布用セットアップと CI が選択する Python 3.11 の環境とは区別してください。

| モデル | 入力と出力 | 実行設定 | 実行記録 |
|---|---|---|---|
| **MPASCNet** | 入力: 48 kHz、ステレオ、48,000 frames / 1 秒。出力: 44.1 kHz、ステレオ、44,100 frames / 1 秒 | chunk 3 秒、overlap 0.5 秒、context 0.5 秒。現行の標準チャンク設定 | [mpascnet-cpu.json](../engines/validation/mpascnet-cpu.json) |
| **Apollo** | 入力: 48 kHz、ステレオ、48,000 frames / 1 秒。出力: 44.1 kHz、ステレオ、44,100 frames / 1 秒 | chunk 3 秒、overlap 0.5 秒、context 0.5 秒。現行の標準チャンク設定 | [apollo-cpu.json](../engines/validation/apollo-cpu.json) |
| **UniverSR** | 入力: 48 kHz、ステレオ、4,800 frames / 0.1 秒。出力: 48 kHz、モノラル、4,800 frames / 0.1 秒 | **縮小試験のみ**。1 step、chunk 0.256 秒、overlap 0 秒、context 0.128 秒 | [universr-cpu-short.json](../engines/validation/universr-cpu-short.json) |

この 3 件では、出力が有限値であること、期待した長さとチャンネル数であること、全無音でないこと、単に入力をそのまま返していないことを確認しました。入力との差があることはモデル実行の確認材料であって、差が好ましいことの証拠ではありません。

### 最終 GitHub Actions の 4 モデル試験

最終 CI では、**Apollo と MPASCNet の両方を Linux x64／Windows x64 で実際に推論し、4 ジョブすべてが成功**しました。各 artifact が上記 commit と run に属することを確認し、ダウンロードした ZIP の SHA-256 を GitHub の artifact digest と照合しました。中身は JSON 1 件だけであることを確認し、その内容を変更せず以下へ保存しています。これにより Actions artifact の保存期間後も実行記録を参照できます。

| モデル | OS・Python | 結果 | 保存した JSON | 元 artifact |
|---|---|---|---|---|
| Apollo | Linux x64 / Python 3.11.18 | **成功** | [ci-20261211-apollo-linux.json](../engines/validation/ci-20261211-apollo-linux.json) | [16477119581](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552/artifacts/16477119581) |
| MPASCNet | Linux x64 / Python 3.11.18 | **成功** | [ci-20261211-mpascnet-linux.json](../engines/validation/ci-20261211-mpascnet-linux.json) | [16477374021](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552/artifacts/16477374021) |
| Apollo | Windows x64 / Python 3.11.9 | **成功** | [ci-20261211-apollo-windows.json](../engines/validation/ci-20261211-apollo-windows.json) | [16478523029](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552/artifacts/16478523029) |
| MPASCNet | Windows x64 / Python 3.11.9 | **成功** | [ci-20261211-mpascnet-windows.json](../engines/validation/ci-20261211-mpascnet-windows.json) | [16477234522](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552/artifacts/16477234522) |

共通設定は **PyTorch 2.8.0+cpu、NumPy 1.26.4、2 threads、seed 42、chunk 3 秒、overlap/context 各 0.5 秒**です。入力はコードから生成した **48 kHz・ステレオ・48,000 frames の 1 秒**で、出力は **44.1 kHz・ステレオ・44,100 frames**です。有限値、長さ・チャンネル数、非無音、非恒等出力の検証に成功しました。

4 記録すべての入力種別は `synthetic stereo tones with fades` で、入力 PCM SHA-256 は既知の生成 fixture の `2a7f78a7d4560ed4396d0c159748775fbd1941df1e9f7228f55d5abf14309875` と一致します。**利用者の音源・個別測定結果は含みません。** 音声ファイルやモデル重みも、この恒久記録へ追加していません。

この成功は時間整合や音質改善の保証ではありません。特に MPASCNet は実験候補であり、出力の総フレーム数が一致しても、区間ごとの時間位置まで原音と一致するとは限りません。

### UniverSR の未確認部分

成功したのは **0.1 秒・1 step・短縮チャンク** の試験です。通常の 4 steps と context を含む約 4 秒のブロックを用いる CPU 試行は、5 分以上経過した後に中断しました。通常設定の実行完了、長い楽曲の処理時間、分割を跨ぐ実モデルの音質は検証済みと扱いません。

### AudioSR の検証状態

**AudioSR は公開 API・配布 wheel・依存関係・モデル metadata の監査とアダプター実装までです。完全なチェックポイントを用いた推論は実行していません。** 専用の Python 3.10/3.11 環境と旧版の依存関係を必要とするため、今回の他モデルの成功から AudioSR の実行成功を推定しません。対応エンジンとしてコードが存在することと、利用者の環境で推論が完了することは別です。[エンジンの導入と検証範囲](../engines/README.md)を参照してください。

### 実行時間と品質に関する解釈

JSON 内の `elapsed_seconds` は、この環境でその試行に要した時間を記録したものです。短い入力に対するパディング、モデルのロード、CPU の競合、モデルごとの設定が異なるため、**モデル間の速度順位や実時間倍率の比較に使いません**。UniverSR は試験時間・steps・ブロック長も異なります。`difference_rms` や `output_peak` についても、復元品質の順位を表す値ではありません。

## 3. MPASCNet と Rust 復元処理の結合確認

実際に推論した MPASCNet の候補を Rust の FullBand 処理へ渡し、書き出しまで確認しました。

| 段階 | 確認した形式 |
|---|---|
| 原音 | 48 kHz、ステレオ、1 秒 |
| MPASCNet 候補 | 44.1 kHz、ステレオ、1 秒 |
| Rust FullBand 出力 | **48 kHz、ステレオ、48,000 frames** |

この確認で得られたアラインメントは **−1,639 samples** でした。周期的な合成音では、異なる周期位置でも高い相関を取り得ます。この値を、モデル固有の一定遅延、正しい位相復元、音質改善を示す値として扱いません。確認できたのは、実モデル候補を異なるサンプルレートから受け入れ、Rust の処理・出力につながることです。

既知の遅延・ゲインを回復する性質は、別の専用回帰テストで扱います。実楽曲の長区間における局所的な遅延や位相の変化は、この 1 秒の結合確認では保証しません。

## 4. GitHub Actions・公開配布物の検証

### 完了した確認

最終 run は 3 OS の通常検証、4 件の実モデル検証、1 件の公開ジョブから成り、**全 8 ジョブが success** です。初回 run の Linux 実描画で検出した `libxkbcommon-x11` 不足は依存パッケージの追加で修正し、最終 run の実描画が成功しました。

| 対象 | 確認済みの結果・根拠 |
|---|---|
| Public repository とソース push | **完了**。[GoryoDog/Suno-Audio-SR](https://github.com/GoryoDog/Suno-Audio-SR) に公開し、上記 commit を検証・リリースした |
| Windows x64 / Linux x64 / macOS Apple Silicon | **すべて成功**。整形、Clippy、Rust テスト、Python worker テスト、release build、CLI／headless GUI smoke、WAV 入出力、アーカイブ作成を [最終 run](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552) で実行 |
| 公式重みの CPU 推論 | **Linux／Windows × Apollo／MPASCNet の 4 件成功**。第 2 節の恒久 JSON を参照 |
| Linux CI の実 GUI 描画 | **成功**。Xvfb 上で実際のネイティブウィンドウを起動し、合成デモを表示した PNG の存在・寸法を確認。[desktop-render-linux artifact](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48694370552/artifacts/16477524553) |
| GitHub Release | **公開済み**。[v0.1.0](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.1.0)、2026年12月11日 **11:03:49 JST**。draft・prerelease ではなく、対象 commit は `6a6291f79c7ca78ec8f1b98ad5b9ec3bab871221` |
| 公開 assets の再ダウンロード・ハッシュ | **成功**。3 OS アーカイブと `SHA256SUMS` の計 4 assets を再取得し、GitHub の digest に全件一致。`SHA256SUMS` の 3 アーカイブも全件一致 |
| 公開アーカイブの metadata | **成功**。全 `BUILD_INFO.json` の version が `0.1.0`、commit が対象 SHA、target が各 OS の期待値と一致 |
| Windows 配布バイナリの形式 | **成功**。取得した `sonora.exe` と `sonora-restore.exe` の両方で PE machine `0x8664`（x86_64）を確認。これは実ウィンドウ操作の試験ではない |
| 取得した Linux 配布物そのものの実行 | **成功**。公開アーカイブ中の CLI `self-test` と GUI `--smoke-test` が終了コード 0。実音声デバイスを使う再生試験ではない |

再ダウンロードした配布物のハッシュ、metadata、PE 検査、Linux の実行結果は [release-validation-v0.1.0.json](release-validation-v0.1.0.json) に記録しています。

パッケージを生成するジョブと実モデルジョブは並列です。配布物の `BUILD_INFO.json` にある `ml_checkpoint_inference: not_tested` は、そのパッケージ検証ジョブ自身の範囲を表します。モデルの実行成功は、別ジョブの上記 4 JSON と Release notes に記録しており、この項目を事後に書き換えていません。

### 引き続き未検証の項目

| 対象 | 現在の状態と理由 |
|---|---|
| ローカル GUI の実描画・スクリーンショット | **実行不可**。Xvfb の実行に必要な Unix socket 作成が、この環境では `EPERM` で禁止されるため |
| Windows/macOS の実ウィンドウ、全 GUI 操作 | **未確認** |
| 実機のオーディオ出力・デバイス切替・聴取 | **未確認**。headless smoke やジョブのテストとは異なる |
| CUDA、Apple MPS、AMD ROCm、DirectML | **ハードウェア検証なし**。今回の実重み記録は CPU のみ |
| 実際の Suno/Udio 楽曲の音質改善 | **未評価**。合成信号の動作確認から一般化しない |
| 参照ありの客観ベンチマーク、MUSHRA、ブラインド嗜好比較 | **未実施**。FAD/ViSQOL 等による復元品質のスコアも今回の実行結果としては報告しない |
| 長い楽曲・多ジャンル・多様な圧縮条件での耐久性 | **体系的な試験は未実施**。短いモデル smoke test と境界処理のユニットテストを一般化しない |

今回成功した Linux CI の描画と、ローカル環境の socket 制限は別の結果です。実ウィンドウを起動できたこと、実機で音が出ること、楽曲が良く聞こえることは、それぞれ別に確認します。

## 5. 今回の結果から言える範囲

Rust のネイティブ処理、Python worker の契約・チャンク結合、Linux／Windows の Apollo・MPASCNet CPU 推論、縮小条件の UniverSR 推論、および MPASCNet と Rust の結合経路について動作する証拠があります。3 OS の CI、Linux の実 GUI 描画、Release 公開、配布物の再取得と整合性確認まで完了しました。AudioSR の完全な推論、実機での音声再生、Windows/macOS の実ウィンドウ操作、生成音楽の知覚的な改善は、残る検証対象です。

採用した制限付き残差合成は、原音を比較基準として保持し、モデルが提案する変更量を調整するための設計です。Suno/Udio のすべての出力に最適である、聴感改善が確定している、すべての対応環境で動作する、という結論は出していません。
