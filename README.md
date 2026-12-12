# Sonora Restore

**生成音楽のための、原音を残して比較できる復元ワークステーション。**

Rust のネイティブ GUI と音声処理を中心に、MPASCNet・Apollo・UniverSR・AudioSR のローカル推論を接続します。Suno/Udio などから取得した音楽の圧縮劣化や帯域欠落を調べ、処理した差分だけを調整して採用するためのアプリです。

**「すべての曲を必ず高音質化する」モデルではありません。** 原曲の声・楽器・定位を守りながら候補を比較する道具です。最新論文からの設計根拠と、まだ確認できていないことを公開します。

- [論文調査と復元方針](docs/research-ja.md)
- [使い方・モデル導入](docs/usage-ja.md)
- [おすすめの処理順・複数段の比較](docs/processing-order-ja.md)
- [フォルダー内のWAVをApollo→AudioSRで一括処理](docs/batch-processing-ja.md)
- [評価方法と検証範囲](docs/evaluation.md)
- [v0.2.5 の低域区間・失敗曲再処理の修正検証](docs/validation-v0.2.5.md) / [v0.2.4 の一括処理検証](docs/validation-v0.2.4.md) / [v0.2.3 の追加監査・修正・検証](docs/validation-v0.2.3.md) / [v0.2.2 のAudioSR候補ノイズ修正](docs/validation-v0.2.2.md)
- [Radeon・Python自動導入の仕組み](docs/radeon-and-setup-ja.md)
- [設計・処理式](docs/architecture.md)
- [第三者モデルとライセンス](docs/model-licenses.md)
- [GitHub Releases](https://github.com/GoryoDog/Suno-Audio-SR/releases)
- [CI/CD](https://github.com/GoryoDog/Suno-Audio-SR/actions)

## 画面

**v0.2.5のAudioSR修正:** 曲の一部で `Digital filter critical frequencies must be 0 < Wn < 1` が発生する前処理境界を修正しました。低音主体の区間でもAI推論を継続します。更新後は `-RetryFailedFrom` で以前の完成曲を保持し、失敗曲だけを別出力先へ再処理できます。[原因と検証](docs/validation-v0.2.5.md) / [再処理コマンド](docs/batch-processing-ja.md)。

**v0.2.4の一括処理:** フォルダー内のWAVへApollo→AudioSRを適用し、両候補・融合済み中間音声・最終音声・ログを保存できます。管理Pythonを自動解決し、再帰探索とhash確認付きの再開に対応します。[コマンドと保存構造](docs/batch-processing-ja.md)。

**v0.2.3の追加監査:** AudioSRの実行ステップ数、SRの帯域設定、Python環境の一致、逆相寄りのステレオの位置合わせ、途中切れファイル、極端なレート変換、DCを含むスペクトル診断を修正しました。既定のAudioSR 50 steps、互換wheel、モデル重みは維持しています。[再現条件・回帰試験・確認範囲](docs/validation-v0.2.3.md)。

**v0.2.0 / v0.2.1でAudioSRのAI candidateが高いノイズになる場合:** v0.2.2では、重み読み込み後に条件入力のスケールが初期値のまま残る不具合を修正しました。新しい配布フォルダーのアプリで候補を生成し直してください。既存の管理Python・AudioSR `.4`・モデル重みはそのまま使えます。候補自体を保存する **Export AI candidate** も追加しました。[原因・確認範囲・更新手順](docs/validation-v0.2.2.md)。

**v0.2.0でAudioSRの `cannot import name 'group' from 'torch.distributed'` が出た場合:** v0.2.1以降を起動し、**AI engine setup → AudioSR → AMD Radeon · ROCm → Install / Repair** を実行してください。管理環境とモデルキャッシュは再利用します。[修正内容と更新手順](docs/validation-v0.2.1.md)。

![Sonora Restore native Rust desktop](docs/images/sonora-restore.png)

v0.2.2のLinux CIで合成テスト音を読み込んだ実際のネイティブ画面です。候補の書き出しは **Export AI candidate** から行います（画像は候補をまだ生成していない状態です）。

![GUIからのPython・GPUエンジン導入](docs/images/sonora-restore-setup.png)

**AI engine setup** から導入欄へ移動できます。上の画像は未導入状態で、**Install / Repair** からPython・依存環境・モデルを準備します。

## できること

| 機能 | 内容 |
|---|---|
| ネイティブ GUI | Rust / egui。ドラッグ＆ドロップ、バックグラウンド処理、進捗、中止 |
| 入力 | WAV、FLAC、MP3、Ogg/Vorbis、対応する AAC/MP4。モノラル・ステレオ |
| 診断 | Sample peak、RMS、DC、フルスケール付近の割合、99.5%パワーロールオフ、左右相関 |
| AI 推論 | GUIからPython・依存環境・モデルを導入。準備後はローカル推論 |
| GPU | AMD Radeon / ROCm、NVIDIA CUDA、Apple MPS の導入プロファイル。実際の演算で利用可否を判定 |
| 復元 | 原音の完全バイパス、DC/ヘッドルーム調整、高域だけの候補合成、実験的な全帯域合成 |
| 保護 | 共通の時間位置・ゲイン合わせ、残差上限、無音窓のゲート、左右連動ゲイン |
| 試聴 | 原音・出力・変更差分。RMSでの再生音量合わせ。RMS は LUFS ではありません |
| 出力 | 32-bit float WAV と JSON処理記録。AI candidate単体もRender前に保存。既存ファイルを上書きしません |
| 再現性 | Cargo.lock、モデルの revision / SHA-256、信号の SHA-256、設定と診断値 |

最初は **Bypass** です。対象の劣化を確認し、AI候補を作るか外部候補を読み込み、変更を聞いてから書き出してください。GUIの表示言語は初期版では英語、日本語の手順を同梱しています。

## 実行

配布アーカイブを展開し、Windowsでは `sonora-restore.exe` を起動します。AIを使うときはエンジンと **Compute backend** を選び、**Install / Repair** を押します。Pythonの事前インストール、PATH設定、`setup_engine.py` の手動実行は不要です。アプリが互換性のあるPython、独立した環境、モデルを準備し、利用するPythonの絶対パスも保存します。

Radeonでは **AMD Radeon · ROCm** を選択できます。Windows 11向けにはAMD公式のROCm 7.2.1 / PyTorch 2.9.1 / Python 3.12構成を固定しています。対応GPUとドライバーが前提で、導入後にGPU上で演算を実行して検査します。GPUを選んだ処理がCPUへ黙って切り替わることはありません。複素FFTだけCPUで処理する場合は画面とレポートに区別して記録します。この開発環境でRadeon実機の推論は未検証です。[対応条件](docs/radeon-and-setup-ja.md)と[操作手順](docs/usage-ja.md)を参照してください。

ソースから:

```sh
cargo run --release -p sonora-desktop
```

Linux のビルドには ALSA / Wayland / X11 の開発ライブラリが必要です。

```sh
sudo apt-get install pkg-config libasound2-dev libudev-dev libxkbcommon-dev libxkbcommon-x11-dev \
  libwayland-dev libx11-dev libxcursor-dev libxrandr-dev libxi-dev libgl1-mesa-dev
```

Windows は MSVC の C++ Build Tools、macOS は Xcode Command Line Tools を利用します。Rust は `rust-toolchain.toml`、解決済み依存は `Cargo.lock` で固定します。

## CLI

```sh
sonora demo --output demo.wav
sonora analyze demo.wav
sonora restore demo.wav --output clean.wav --mode cleanup --remove-dc
sonora restore source.wav --candidate candidate.wav --output repaired.wav \
  --mode full-band --strength 0.25 --residual-db -12
sonora restore source.wav --candidate superresolved.wav --output extended.wav \
  --mode high-band --cutoff 12000 --transition 2000 --strength 0.25
sonora self-test
```

高域合成は最低48 kHzに再サンプリングし、元のサンプルレートが48 kHzより高い場合はそれを維持します。全帯域合成は原音のサンプルレートを維持します。サンプルレート変換だけでは欠けた周波数は復元されません。

## 方針

2026年12月11日時点の一次資料を調査し、復元対象を分けました。MPASCNet / Apollo は圧縮音楽、UniverSR / AudioSR は帯域拡張の候補です。SonicMaster、SAGA-SR、RESTORE、LOUDAR、A2SBなども比較していますが、利用条件・配布物・対象領域・導入負荷を確認し、初期版では対応を絞っています。[調査報告](docs/research-ja.md)に選定理由を記載しています。

ここで実装した残差合成は論文を参考にした独自の工学設計であり、Sunoへの効果が検証済みの新しいSOTAという主張ではありません。合成信号による回帰試験、実モデルの動作確認、実際の楽曲に対する聴取評価は別々に扱います。

## CI と配布

プッシュとPRで Windows x64、Linux x64、macOS Apple Silicon を検証するワークフローを用意しています。整形、Clippy、Rustテスト、Pythonワーカーテスト、CLIとGUIのヘッドレス試験、音声書き出しを確認し、Linuxでは実際のウィンドウを描画してPNGを保存します。

`vX.Y.Z` タグがCargoのバージョンと一致し、全対象の検証が成功したときだけ、アーカイブ・SHA256SUMS・ビルド情報を GitHub Releases に公開します。初回はActionsの **Run workflow** で `main` を選び、`publish_release` を有効にしても公開できます。手動公開は既存タグを上書きせず、検証したコミットに新しいタグを作ります。現在の実行結果は [検証記録](docs/validation-v0.2.5.md) と [Actions](https://github.com/GoryoDog/Suno-Audio-SR/actions) を参照してください。

コミットメッセージの先頭行を Cargo の版と一致する `release: v0.2.5` の形式にして `main` へ push する方法でも、全検証成功後にそのコミットを指す新しいタグと Release を作成できます（通常の push では公開せず、既存タグは上書きしません）。

キャンセルされた実行は公開せず、main 経由では公開直前にもリモートの main が検証対象の commit と一致することを確認します。

通常の main push・PR はモデル重みを取得しない CI です。3 OSで実際の配布GUIを使い、新規フォルダーへのPython自動取得・パス解決も確認します。

リリース時は **Windows / Linux × Apollo / MPASCNet / UniverSR / AudioSR の8試験**が追加され、すべての成功が公開条件です。配布アーカイブを展開し、GUIと共通の導入処理で新しいPython環境と重みを取得した後、2秒の非周期的ステレオ合成音を実モデルで処理します。AudioSRは既定50ステップ、UniverSRは既定4ステップと通常のチャンク設定です。続いてRustの **Full-band / High-band** の両方で合成・書き出しを行い、尺、有限値、ステレオ、Side、上限、無効候補の拒否を検査します。

試験結果はOS・モデル別artifactに保存します。パッケージ内の `BUILD_INFO.json` はビルド時点の記録なので、後続のモデル試験結果はRelease notesとActionsを参照してください。Radeon実機用には別の手動ワークフロー `Radeon hardware validation` を用意し、実GPU名・HIP版・演算プローブ・Full-band結果を記録します。一般のGitHubホステッドCPU runnerの成功をRadeon動作実績として扱いません。

推論が完了し出力の長さが合うことは、局所的な時間整合や音質改善の保証ではありません。特に MPASCNet は実験候補として扱い、原音との時間位置と聴感を別に確認します。

Python・PyTorch・モデル重みはネイティブ配布アーカイブに含まず、GUIで導入時に取得します。AudioSRの重みだけで約6.18GBあります。配布バイナリのコード署名・公証は行っていません。macOS版は `.app` / DMG ではなくネイティブ実行ファイルを含むアーカイブです。

## ライセンス

このリポジトリの独自コードは MIT です。第三者モデル・そのソース・重みの条件は別です。[モデル一覧](docs/model-licenses.md)を確認してください。利用者の音声や重みを、このリポジトリやリリースへ自動アップロードする機能はありません。
