# 実行検証の記録

記録日: **2026年12月11日（日本時間）**。対象バージョン: **0.1.0**。

この文書は、今回の開発環境で実際に確認したことと、実装したもののまだ実行していない検証を区別します。**ビルド、合成信号のテスト、学習済みモデルの推論成功は、Suno/Udio の楽曲の音質改善を実証するものではありません。** 研究上の根拠は [論文調査](research-ja.md)、今後の音質評価方法は [評価手順](evaluation.md)、実装の指摘と修正は [コードレビュー](code-review.md)を参照してください。

## 1. ローカルで確認したこと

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

公開ゲートは、全プラットフォームの `verify` 成功と、任意の `real_model_smoke` の成功または未選択による skipped を要求します。指定したモデル試験が失敗・キャンセルされた場合は公開しません。タグ push、明示的な手動公開に加え、`main` へ push したコミットの先頭行が `release: v<package version>` と厳密に一致する場合にも公開できます。先頭行の余分な文字・異なるバージョン・対象 commit の不一致は検証で拒否し、それ以外の通常の main push は公開対象になりません。main リリースコミットと手動公開では、既存タグのないことを確認してから検証済み commit を指すタグを作ります。これらの構文、公開ゲート 12 条件、および合成アーカイブとイベントを使った metadata・コミットメッセージの 13 条件をローカルで確認しました。

## 2. 実際の学習済みモデルによる推論

以下の 3 件は、模擬モデルではなく、公式の学習済み重みを用いた CPU 実行です。いずれも正弦波を組み合わせてフェードを付けた合成音で、利用者の楽曲は使用していません。記録には model/source revision、重み SHA-256、入出力 PCM SHA-256、seed、設定、環境を含めています。

共通の実行環境は **Linux x86_64、Python 3.12.16、PyTorch 2.8.0+cpu、NumPy 1.26.4、CPU 4 threads、seed 42** です。配布用セットアップと CI が選択する Python 3.11 の環境とは区別してください。

| モデル | 入力と出力 | 実行設定 | 実行記録 |
|---|---|---|---|
| **MPASCNet** | 入力: 48 kHz、ステレオ、48,000 frames / 1 秒。出力: 44.1 kHz、ステレオ、44,100 frames / 1 秒 | chunk 3 秒、overlap 0.5 秒、context 0.5 秒。現行の標準チャンク設定 | [mpascnet-cpu.json](../engines/validation/mpascnet-cpu.json) |
| **Apollo** | 入力: 48 kHz、ステレオ、48,000 frames / 1 秒。出力: 44.1 kHz、ステレオ、44,100 frames / 1 秒 | chunk 3 秒、overlap 0.5 秒、context 0.5 秒。現行の標準チャンク設定 | [apollo-cpu.json](../engines/validation/apollo-cpu.json) |
| **UniverSR** | 入力: 48 kHz、ステレオ、4,800 frames / 0.1 秒。出力: 48 kHz、モノラル、4,800 frames / 0.1 秒 | **縮小試験のみ**。1 step、chunk 0.256 秒、overlap 0 秒、context 0.128 秒 | [universr-cpu-short.json](../engines/validation/universr-cpu-short.json) |

この 3 件では、出力が有限値であること、期待した長さとチャンネル数であること、全無音でないこと、単に入力をそのまま返していないことを確認しました。入力との差があることはモデル実行の確認材料であって、差が好ましいことの証拠ではありません。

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

## 4. 未実行・実行できなかった検証

| 対象 | 現在の状態と理由 |
|---|---|
| GitHub public repository | **作成済み**。[GoryoDog/Suno-Audio-SR](https://github.com/GoryoDog/Suno-Audio-SR)。ユーザーが用意した公開先へのソース反映と初回 CI/CD を進行中 |
| GitHub Actions の 3 OS 実行 | **実行開始**。[初回 run](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48692045732)で3 OSのRustテストは成功。Linuxの実描画で不足した `libxkbcommon-x11` を追加し、再検証へ進行中。最終結果はActionsと配布物の `BUILD_INFO.json`を参照 |
| GitHub Release の公開・配布物のダウンロード検証 | **未実行**。公開用ジョブと metadata/hash 検証は実装済み |
| ローカル GUI の実描画・スクリーンショット | **実行不可**。Xvfb の実行に必要な Unix socket 作成が、この環境では `EPERM` で禁止されるため |
| Linux CI の GUI 描画ゲート | 初回の実行でX11用のxkbcommon依存不足を検出し、CI依存パッケージを修正。再検証結果はActionsの `desktop-render-linux` artifactを参照 |
| Windows/macOS の実ウィンドウ、全 GUI 操作 | **未確認** |
| 実機のオーディオ出力・デバイス切替・聴取 | **未確認**。headless smoke やジョブのテストとは異なる |
| CUDA、Apple MPS、AMD ROCm、DirectML | **ハードウェア検証なし**。今回の実重み記録は CPU のみ |
| 実際の Suno/Udio 楽曲の音質改善 | **未評価**。合成信号の動作確認から一般化しない |
| 参照ありの客観ベンチマーク、MUSHRA、ブラインド嗜好比較 | **未実施**。FAD/ViSQOL 等による復元品質のスコアも今回の実行結果としては報告しない |
| 長い楽曲・多ジャンル・多様な圧縮条件での耐久性 | **未検証**。短いモデル smoke test と境界処理のユニットテストを区別する |

公開先への push と検証・公開が完了した場合は、この表を実際の repository・Actions run・Release の URL と結果に置き換えて更新します。手順を用意しただけで成功表示へ変更しません。

## 5. 今回の結果から言える範囲

Rust のネイティブ処理、Python worker の契約・チャンク結合、MPASCNet/Apollo の短い CPU 推論、縮小条件の UniverSR 推論、および MPASCNet と Rust の結合経路について動作する証拠があります。AudioSR の完全な推論、実機での音声再生と生成音楽の知覚的な改善は、残る検証対象です。遠隔 CI/CD の最新結果は上記の公開先と `BUILD_INFO.json` を確認してください。

採用した制限付き残差合成は、原音を比較基準として保持し、モデルが提案する変更量を調整するための設計です。Suno/Udio のすべての出力に最適である、聴感改善が確定している、すべての対応環境で動作する、という結論は出していません。
