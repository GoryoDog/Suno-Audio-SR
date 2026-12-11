# Sonora Restore

**生成音楽のための、原音を残して比較できる復元ワークステーション。**

Rust のネイティブ GUI と音声処理を中心に、MPASCNet・Apollo・UniverSR・AudioSR のローカル推論を接続します。Suno/Udio などから取得した音楽の圧縮劣化や帯域欠落を調べ、処理した差分だけを調整して採用するためのアプリです。

**「すべての曲を必ず高音質化する」モデルではありません。** 原曲の声・楽器・定位を守りながら候補を比較する道具です。最新論文からの設計根拠と、まだ確認できていないことを公開します。

- [論文調査と復元方針](docs/research-ja.md)
- [使い方・モデル導入](docs/usage-ja.md)
- [評価方法と検証範囲](docs/evaluation.md)
- [実際に行った検証の記録](docs/validation.md)
- [設計・処理式](docs/architecture.md)
- [第三者モデルとライセンス](docs/model-licenses.md)
- [GitHub Releases](https://github.com/GoryoDog/Suno-Audio-SR/releases)
- [CI/CD](https://github.com/GoryoDog/Suno-Audio-SR/actions)

## 画面

![Sonora Restore native Rust desktop](docs/images/sonora-restore.png)

Linux CIで合成テスト音を読み込んだ実際のネイティブ画面です。

## できること

| 機能 | 内容 |
|---|---|
| ネイティブ GUI | Rust / egui。ドラッグ＆ドロップ、バックグラウンド処理、進捗、中止 |
| 入力 | WAV、FLAC、MP3、Ogg/Vorbis、対応する AAC/MP4。モノラル・ステレオ |
| 診断 | Sample peak、RMS、DC、フルスケール付近の割合、99.5%パワーロールオフ、左右相関 |
| AI 推論 | 任意導入の Python ワーカー。モデルの準備後はローカル推論 |
| 復元 | 原音の完全バイパス、DC/ヘッドルーム調整、高域だけの候補合成、実験的な全帯域合成 |
| 保護 | 共通の時間位置・ゲイン合わせ、残差上限、無音窓のゲート、左右連動ゲイン |
| 試聴 | 原音・出力・変更差分。RMSでの再生音量合わせ。RMS は LUFS ではありません |
| 出力 | 32-bit float WAV と JSON処理記録。既存ファイルを上書きしません |
| 再現性 | Cargo.lock、モデルの revision / SHA-256、信号の SHA-256、設定と診断値 |

最初は **Bypass** です。対象の劣化を確認し、AI候補を作るか外部候補を読み込み、変更を聞いてから書き出してください。GUIの表示言語は初期版では英語、日本語の手順を同梱しています。

## 実行

配布アーカイブを展開し、Windowsでは `sonora-restore.exe` を起動します。GUI・通常の音声入出力・解析・候補合成には Python やGPUは不要です。AI候補の生成には別途 Python環境とモデルを準備します。手順は [usage-ja.md](docs/usage-ja.md) を参照してください。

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

`vX.Y.Z` タグがCargoのバージョンと一致し、全対象の検証が成功したときだけ、アーカイブ・SHA256SUMS・ビルド情報を GitHub Releases に公開します。初回はActionsの **Run workflow** で `main` を選び、`publish_release` を有効にしても公開できます。手動公開は既存タグを上書きせず、検証したコミットに新しいタグを作ります。現在の実行結果は [検証記録](docs/validation.md) と [Actions](https://github.com/GoryoDog/Suno-Audio-SR/actions) を参照してください。

コミットメッセージの先頭行を Cargo の版と一致する `release: v0.1.0` の形式にして `main` へ push する方法でも、全検証成功後にそのコミットを指す新しいタグと Release を作成できます（通常の push では公開せず、既存タグは上書きしません）。

キャンセルされた実行は公開せず、main 経由では公開直前にもリモートの main が検証対象の commit と一致することを確認します。

通常の main push・PR はモデル重みを取得しない軽量な CI です。リリース用の main コミット・タグ push では、Linux と Windows の 2 OS × Apollo と MPASCNet の 2 モデルで、公式重みを用いた 1 秒の合成音の CPU 推論を自動実行し、4 試験すべての成功を公開条件にします。手動実行では `real_model_smoke` の選択で同じ試験を追加できます。モデルの証跡は OS・モデル別 artifact と Release notes に記録し、並列で作る配布物の `BUILD_INFO.json` 内の `ml_checkpoint_inference` は `not_tested` のままにします。

推論が完了し出力の長さが合うことは、局所的な時間整合や音質改善の保証ではありません。特に MPASCNet は実験候補として扱い、原音との時間位置と聴感を別に確認します。

Python・PyTorch・モデル重みはネイティブ配布アーカイブに含みません。通常のCIも巨大モデルをダウンロードしません。初期配布バイナリのコード署名・公証は行っていません。macOS版は `.app` / DMG ではなくネイティブ実行ファイルを含むアーカイブです。

## ライセンス

このリポジトリの独自コードは MIT です。第三者モデル・そのソース・重みの条件は別です。[モデル一覧](docs/model-licenses.md)を確認してください。利用者の音声や重みを、このリポジトリやリリースへ自動アップロードする機能はありません。
