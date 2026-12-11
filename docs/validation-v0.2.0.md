# v0.2.0 検証記録

**後続修正:** v0.2.0のWindows ROCm AudioSRでは、推論に不要なCLAPの先行importによる `torch.distributed.group` ImportErrorが報告されました。通常CPU版PyTorchの成功では検出できなかった互換性問題です。[v0.2.1](validation-v0.2.1.md)で修正し、実際のWindows AMD wheelによる再現・修正確認を公開条件に追加しました。このページのv0.2.0 CPU試験結果は当時の検証範囲を示す履歴です。

検証日: 2026-12-11（日本時間）。過去の短縮実験は [v0.1の記録](validation.md) に保持しています。このページはGUI自動導入、Radeon対応コード、4モデルの通常条件でのFull-band試験を対象にします。


## 公開後に確定したCI結果

**v0.2.0は2026-12-11 13:07 JSTに公開済みです。** [Release](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.0)のsource commitは `1ae48843c1d2dbbd645cbe058d465b29c8a5ef37`。最終 [CI run 48709412473](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48709412473) は、3 OSの検証・8モデル試験・公開の **12ジョブすべて成功**しました。

| モデル | Windows CPU | Linux CPU | サンプリング |
|---|---|---|---|
| Apollo | 自動導入・実推論・両合成mode成功 | 同左 | 既定block |
| MPASCNet | 自動導入・実推論・両合成mode成功 | 同左 | 既定block |
| UniverSR | 自動導入・実推論・両合成mode成功 | 同左 | 4 steps・既定block |
| AudioSR Basic | 自動導入・実推論・両合成mode成功 | 同左 | 50 DDIM steps・既定block |

[16件の導入・Full-band JSONと出所一覧](../engines/validation/ci-v0.2.0/evidence-index.json)を保存しました。artifact SHA-256、各JSONのSHA-256、app版・commit・backend・既定設定・準備完了を照合しています。FullBand JSON単体のcommit欄はなく、同artifactのmanaged-install `package_commit` とartifactの `workflow_run.head_sha` によって出所を連結します。

公開されたWindows/Linux/macOSアーカイブを実際に取得し、GitHubのasset digest・SHA256SUMS・BUILD_INFOの版とcommitが一致することを確認しました。Windows実行ファイルはPE x86-64です。[Release・12ジョブ・配布物の検証JSON](release-validation-v0.2.0.json)を保存しました。

修正版の通常画面とsetup画面は異なる画像で、導入コントロールが表示範囲に入ることを目視でも確認しました。[画像と出所](images/sonora-restore-v0.2.0-provenance.json)を保存しています。Radeon実機の成功はこのCPU CIに含まれません。

## 合格の意味

導入・実モデル推論・Rust合成の整合性を検査しています。合格は、Suno等の楽曲の音質改善、Radeon実機での完走、すべてのGPUのVRAM適合を一括で保証しません。CPUの結果とGPUの実使用、合成信号と実楽曲、読み込みと50ステップの完走を区別します。

## ネイティブGUIと自動導入

- Rust workspace: core14件、desktop既存16件成功。導入中止状態の関連4件と、撮影時点でセットアップ欄が見える追加回帰を実行して成功しました。追加後のdesktopは計18件（通常17件＋fixture 1件）です。desktopのignored 1件は親テストから起動する待機用子プロセスfixtureです。
- desktopの整形、check、all-target Clippy、実行ファイルのヘッドレス音声読込・書出し試験が成功しました。
- 新規ディレクトリで実際にuvを取得し、固定ハッシュ照合後にmanaged Pythonを取得しました。Apollo CPUは3.11.18、AudioSR CPUはsetup planに従って3.12.16へ切り替わりました。
- このローカルbootstrap試験は `operation=bootstrap, bootstrap_verified=true, verified=false, ready=false` です。Pythonだけの確認をエンジンの導入・推論成功とはしていません。
- WindowsのJob Object / Unix process groupによる中止、日本語JSONと空白入りパス、設定復元、エンジン間のPython取り違え防止、未検証の旧環境検出をテストしました。

ローカルのPython軽量テストは48件中46件成功、2件は実モデル環境を要する条件付き試験です。別途、実checkpointによるApolloのFFT分離一致・AudioSR条件エンコーダーの同等性を実行しました。Full-band契約と互換wheelのテスト20件も成功しました。

最終配布物のCIは3 OSで同じnative RuntimeManagerを実行します。モデル用の8ジョブは配布アーカイブそのものを使い、新しい管理ディレクトリへのPython・依存・モデルの導入まで行います。テスト用Pythonから推論環境のPythonパスを渡す抜け道は使いません。

## CPUでの通常条件の実モデル試験

共通の公開fixtureは、2秒・48 kHz・ステレオ、非周期的なchirp・transient・noiseと独立したSide成分です。入力は短くてもモデルには既定のチャンクとcontextを渡し、短縮条件を通常設定と呼びません。

| エンジン | 設定 | ローカル結果 | 証跡 |
|---|---|---|---|
| Apollo | core3秒 + 両端0.5秒context | Full-band / High-band 成功 | [JSON](../engines/validation/v0.2.0-apollo-default-cpu.json) |
| MPASCNet | core3秒 + 両端0.5秒context | Full-band / High-band 成功 | [JSON](../engines/validation/v0.2.0-mpascnet-default-cpu.json) |
| UniverSR | 4ステップ、core3秒 + 両端0.5秒context | Full-band / High-band 成功 | [JSON](../engines/validation/v0.2.0-universr-default-cpu.json) |
| AudioSR Basic | 50 DDIMステップ、core4.096秒 + 両端0.512秒context | Full-band / High-band 成功 | [JSON](../engines/validation/v0.2.0-audiosr-default-cpu.json) |

試験は次を確認します。

- 実モデルの出力が有限値で、期待する尺・チャンネル数を満たし、単なるidentityや全無音ではない。
- 指定したbackendと実際のdeviceが一致する。GPU要求にCPU結果を当てない。
- Rust0.2.0によるFull-band / High-bandの両方で書き出せる。
- 出力の48 kHz・96,000 frames・2 ch、サンプルピーク上限を保持する。
- モノラルSR候補の合成では、共通出力ゲインを考慮して元のSideを保持する。UniverSRとAudioSRの最大誤差は約7.45×10⁻⁹でした。
- 無関係な候補、NaN/Inf、尺が異なる候補を拒否し、失敗したWAV/JSONを残さない。
- 10 kHz未満と14 kHz以上の残差を別々に記録する。数値を音質スコアへ変換しない。

UniverSRの既定4ステップのローカル試験は約228秒、サンプリングしたworker RSS最大値は約2,879 MiBでした。CPU負荷、モデル読込、padding等を含む特定環境での観測で、速度ランキングや最大RAM保証ではありません。AudioSRも既定50ステップを完走し、約106秒、観測RSS最大約4,201 MiBでした。いずれも通常の設定でpaddingを含む短い合成音の実行結果です。macOSの実モデル推論はこの8ジョブの対象外です。

### 実画面の確認で修正した点

最初のCIは2枚のPNG生成に成功しましたが、目視では通常画面とセットアップ画面が同一でした。描画の第2passで撮影するタイミングと予約スクロールの反映が合わないことを確認し、セットアップ欄へのプログラムスクロールを即時反映へ変更しました。1220×840と900×660の両サイズで、第2passのCompute backend / Install / Repairがclip範囲内に見える回帰テストを追加しました。修正前の失敗と修正後の成功を確認し、CIにも2枚が同一なら失敗する検査を追加しています。最初の画像はセットアップ画面の証拠として採用しません。

### AudioSRで見つけた実際の問題

元のAudioSR0.0.7は古い依存制約、TorchAudio2.9の読込変更、未使用CLAP/tokenizerの初期化、動的importのmatplotlib依存がありました。互換wheelでは依存を明示し、ネットワークなしのimportとモデル構築経路を確認します。

この開発環境では、重みを取得できても構築時に約5 GiBの観測RSSでプロセスがsignal9終了する状況を再現しました。ホスト表示メモリーから利用可能量を断定せず、失敗した実験を50ステップ成功には数えていません。通常推論で使われないCLAP、EMAコンテナー、条件付けVAEのdecoder/vocoderを作らず、有効なencoder・拡散器・主VAEの重みを保持する省メモリ化を実施しています。省メモリ化後は50ステップ、vocoder、後処理、Rustの両モード書出しまで完走しました。required missing keysは0で、除外は未使用CLAP507keys・EMA1106keys・条件側合成396keysに限定しています。静的監査、数値同等性検査、最終推論の結果をそれぞれ記録しています。

条件付けVAEの数値同等性は、公式checkpointの元AutoencoderKL全506keysとencode-onlyの有効110keysをstrict loadし、同じ合成mel `[1,1,32,256]` でposterior mean/logvarを比較しました。両方とも最大誤差0、encode自体は同一の元functionを継承しています。[同等性JSON](../engines/validation/v0.2.0-audiosr-condition-encoder-equivalence.json) と [再現スクリプト](../scripts/test_audiosr_encoder_equivalence.py) を公開しています。これはその入力での数値一致とコード経路の検証で、全デバイスの完全一致保証ではありません。

## 提供音源による非公開の確認

提供された原音の短い抜粋で、UniverSRの4ステップとAudioSRの50ステップによる候補生成から、Full-band / High-bandの両モードの合成まで実行しました。技術的な出力条件の合格と、原音との相関に関する警告を含む個別結果は非公開の比較レポートへ記録しています。UniverSRの抜粋は1回の処理へまとめるためcore4秒・両端0.5秒contextを用いており、上の既定chunk試験とは別です。AudioSRの抜粋は既定blockです。

元音、加工音、音源を識別する個別ハッシュや個別の測定結果は公開リポジトリに含めません。抜粋での技術的成功は、全曲の音質改善や盲検聴取評価の成功ではありません。

## Radeonの検証範囲

[AMD公式Windows/Linux wheelの実URLとMETADATA](radeon-wheel-metadata-v0.2.0.json)を確認し、Python3.12・Torch2.9.1・ROCm7.2.1の依存関係を構成しました。デバイス選択、HIP/CUDA区別、GPU要求をCPUで成功にしない処理、FFTだけのCPU分離と表示をテストしています。Apolloでは公式CPU forwardとFFT分離forwardが同じ出力になることを実checkpointで確認しました。

**この開発ホストにはRadeonがなく、Radeon上のモデル推論成功は未取得です。** 対応プロファイルの実装やCPU試験をGPU実績として表現しません。別の手動 [Radeon hardware validation](../.github/workflows/radeon-validation.yml) は実GPU名、HIP版、演算配置と4モデルの推論結果を記録します。

## 公開条件と証跡

[Test, package and release](../.github/workflows/ci-release.yml) は3 OSのネイティブ試験に加え、Windows/Linux × 4モデルの自動導入・通常設定推論・両合成モードの成功を公開条件にします。手動公開でもモデル試験を省略できません。

各ジョブの `managed-install.json` と `fullband.json`、3 OSのbootstrap証跡、Linuxの通常画面とsetup画面のPNGをartifactへ保存します。モデル重み・ユーザー音声はartifactへ入れません。配布アーカイブはSHA256SUMSで確認でき、BUILD_INFOにversion・target・source commitを記録します。後続のモデル試験はBUILD_INFOの作成後に行うため、結果は別artifactとRelease notesで確認します。

最新の確定した結果は [Actions](https://github.com/GoryoDog/Suno-Audio-SR/actions) と [Releases](https://github.com/GoryoDog/Suno-Audio-SR/releases) を参照してください。未完了・失敗した実行からReleaseを作成しません。
