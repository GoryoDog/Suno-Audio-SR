# v0.2.4 — Apollo + AudioSR一括処理の検証範囲

## 追加した機能

ディレクトリ内の各WAVを、Apollo候補生成、Rust FullBand融合、融合済みWAVからのAudioSR候補生成、Rust HighBand融合の順に処理します。2種類の候補・融合済み中間WAV・最終WAV、各段のログとJSONを保持します。実際の操作は[一括処理ガイド](batch-processing-ja.md)に記載しています。

モデル重み、AudioSRのスケール修正、通常50 steps、既存backend profileは変更していません。v0.2.3で修正した7系統の不具合とその検証は、[前版の監査報告](validation-v0.2.3.md)を参照してください。

## 管理Pythonと終了処理

nativeの `--batch-restore` が既存RuntimeManagerでPythonをbootstrapし、stdlibだけのcoordinatorを起動します。bootstrapはモデル準備完了と区別します。coordinatorが同じRuntimeManagerのheadless入口でApolloとAudioSRをそれぞれ検査・準備し、返された専用Pythonを使います。venvのsymlinkをbase Pythonへ解決してモデル依存を失うことを避け、`PYTHONHOME`／`PYTHONPATH`は除去します。

各段は別プロセスで順番に実行します。Unixでは最外側のbatch process groupへnested installerも残し、markerの値を実PGIDと照合します。通常GUIのプロセス所有は維持します。Windowsは既存JobObjectを使い、PowerShell wrapperが中断時に終了させるnative parentの下へ子孫を保持します。直接Pythonでcoordinatorを実行する場合も、自身が起動したprocess groupを回収します。

## 保存と再開の契約

入力の相対パスと元ファイル名を保持し、各試行は別のattemptへ保存します。完成した段は、入力・設定・使用コード・管理環境・record・出力のhashが一致する場合だけ再開でskipします。完了済みのmanifest／WAV／ログ／reportを書き直しません。未確定の途中ファイルは保持し、成功結果と区別します。

workerのexit codeに加え、error event、返却engine・backend・model revision・weights・seed・stepsと、実WAVのsample rate・channels・frames・有限値を検査します。融合結果では実WAVのPCM hashをRust ProcessReportと照合します。入力を処理の前後で再ハッシュし、途中変更された音源からの結果を確定しません。

候補の診断flagsとwarningsは保持し、summaryに `review_required` を集計します。警告だけを理由に原音へ置き換えたり、モデルを変更したりしません。任意曲の警告と、既知の合成テスト信号に対する異常なし条件は区別します。

## ローカル検証

Python engine suiteは78件中77成功、任意のApollo公式重み比較1件skipでした。script suiteは64件成功しました。このうち一括処理の15件は、実際のsubprocessと小さいfloat WAVを用いた制御・保存契約の試験、batch CI harnessの19件は検証ロジックの契約試験です。代理プロセスの結果を実モデルの推論・音質の証拠として扱いません。[ローカル記録](../engines/validation/batch-v0.2.4/local-python-tests.json)を保存しています。

native launcherについては、実 `process.rs`・`runtime.rs`・`batch.rs` を直接読み込む最小Cargo harnessで10件成功、意図的なsubprocess fixture 1件ignored、Clippy成功を確認しました。これは独立したCargo lockによるローカル検査であり、配布アプリ全体とリポジトリlockの検証はnative CIで行います。

## 配布前に必須とするCI

従来の3 OS native、4モデル×2 OS、Windows AMD wheelに、**WindowsとLinuxの実batch chain**を加えています。公開を含む全15ジョブが成功した場合にだけReleaseを作成します。

batch CIは同じrunの配布アーカイブを使用し、管理Pythonを新規runtimeへ自動取得するnative入口から開始します。日本語・空白・サブフォルダー・大文字の拡張子を含む2つの公開可能な合成WAVを、実Apollo／AudioSRで処理します。全4段階の成果物、元の入力・候補・融合baselineの対応、modelとdeviceの記録、実WAVとRust reportを照合します。

さらに、保存したApollo融合WAVのmono Midから診断値を再計算し、AudioSRが記録したreference診断と比較します。これはargv／ファイルSHAに加える実信号の照合であり、有限個の診断値だけで波形の一意性を証明する主張ではありません。既知fixtureのAudioSR候補にはspectral flagsがないことを求めます。

完全resumeでは推論の再実行0回、成果物・manifest・report・logのbytesとmtime不変を求めます。設定変更後のresumeは推論前に拒否することを確認します。Windowsでは、このresumeを同梱PowerShell wrapper経由でも実行します。

hosted CIのモデル処理はCPUです。Radeon実機、実オーディオデバイス、主観的な改善や処理順の最適性を検証したとは扱いません。実行結果は以下に記録しています。


## 最終CIの実行結果

検証したソースは `d7c0484b225b8e30e02be814dd124edfecd08b4a`、[Actions run 48791564510](https://github.com/GoryoDog/Suno-Audio-SR/actions/runs/48791564510)です。**native 3件、実モデル8件、Windows AMD wheel 1件、一括処理2件、公開1件の全15ジョブが成功しました。**

| 検証 | 実際の結果 |
|---|---|
| Windows x64 / Linux x64 / macOS arm64 | 各OSでRust core 21件・desktop 26件成功、fmt・Clippy・release build・管理Python bootstrap・CLI・headless GUI・配布作成が成功 |
| Linux実GUI | 通常画面とSetup画面を実native rendererで起動し、各1220×840のPNGを保存 |
| Apollo / MPASCNet / AudioSR / UniverSR × Windows / Linux | GUIと共通のRuntimeManagerで新規環境を導入し、固定checkpointのCPU候補生成・Rust FullBand / HighBand・書き出しを実行。8件すべて成功 |
| Apollo→AudioSRの一括処理 × Windows / Linux | 各OSで日本語・空白・入れ子・大文字拡張子を含む合成WAV 2本、8段階。各入力の4出力と全段の由来を照合 |
| PowerShell | Windows標準のPowerShell **5.1.20348.5773** で同梱wrapperから正常resume。5.1側の引数転送を実行 |
| AudioSRの50-step読み込み比較 | Linuxで修正版と独立copy-load参照の96,000 samplesがbit単位で一致、最大絶対誤差0・RMSE 0 |
| Windows AMD wheel | 旧distributed import失敗の再現、修正版import、実upstream回帰6件・skip 0、50-step CPU推論と両融合が成功 |

[native実ログの検証記録](../engines/validation/batch-v0.2.4/native-ci-tests.json)に各testの成功行と件数を保存しています。Rust ignored 2件は親試験から明示起動されるsubprocess fixtureです。軽量native CIのPython workerは68成功・モデル依存の任意試験10 skip。script suiteはLinux64成功、macOS63成功・Linux専用1 skip、Windows61成功・Unix／symlink関連3 skipでした。実checkpointの検証は、別のモデルジョブで実行しています。

### 一括処理の信号・再開の照合

両OSの2入力それぞれで、AudioSR workerが記録したreference 21数値と、保存済みApollo融合WAVのmono Midから再計算した値が一致し、**最大絶対差は0.0**でした。コマンド引数、ファイルSHA、Rust PCM hashの照合と併用しています。AudioSRは通常の50 steps、latent／conditioning scaleは両方 `0.3342401385307312`、shared referenceも確認できました。既知合成fixtureのspectral flagsは全件空でした。

正常resumeでは **推論・融合stage 0回**、各OSで**47成果物のSHA・サイズ・mtimeがすべて不変**でした。AudioSR strengthを0.25から0.30へ変えたresumeは、configuration mismatchを報告して終了コード1、stage 0回で拒否し、保存済み成果物も不変でした。元の入力WAVもbytes・mtimeを維持しています。

AudioSR後の最終Side成分はApollo融合結果を基準に照合し、linked gainを考慮した最大絶対誤差は全4例で `7.450580596923828e-09` でした。Apollo自体はstereoを処理するため、ここで保持を確認しているのは最初の原音ではなく、**Apollo融合後のSide**です。

- [Windows batchの元JSON](../engines/validation/ci-v0.2.4/model-batch-apollo-audiosr-windows-2022/batch-ci-evidence.json)
- [Linux batchの元JSON](../engines/validation/ci-v0.2.4/model-batch-apollo-audiosr-ubuntu-22.04/batch-ci-evidence.json)
- [AudioSRの独立copy-load比較](../engines/validation/ci-v0.2.4/model-fullband-audiosr-ubuntu-22.04/audiosr-load-equivalence.json)

これらは短い公開可能な合成信号の実行・信号整合性検証です。任意の長さやジャンルの楽曲で聴感が改善すること、物理Radeonのkernel実行を証明するものではありません。

### 最初のCI試行で修正した試験側の問題

最初のWindows試行では、nested cancellation試験のready行を受け取れず失敗し、公開を停止しました。試験用PythonがWindows GUI subsystemの子exeを標準ハンドル未指定で起動していたことが、空のcaptureと30秒待機の原因でした。production coordinatorと同様に標準入力・出力・エラーを明示し、fixtureエラーも伝えるよう修正しました。終了処理本体は変更していません。最終runでは、Windowsを含む3OSで同じ子孫終了試験が成功しています。[初回試行と修正の記録](../engines/validation/batch-v0.2.4/pre-release-attempts.json)を残しました。

## CI証跡と公開アーカイブ

[CI証跡index](../engines/validation/ci-v0.2.4/index.json)から、環境・モデル・batch検証の**14 artifact ZIP / 24 JSON**を確認できます。ZIPのGitHub API digest・サイズを検査し、JSONはWindows CRLFを含め元のbytesのまま保存しました。音源・モデル重みは含めていません。

**2026年12月11日 22:41:26 JST**、[v0.2.4](https://github.com/GoryoDog/Suno-Audio-SR/releases/tag/v0.2.4)を公開しました。tagは上記の検証済みコミットを指しています。

公開後の3OSアーカイブと `SHA256SUMS` を再ダウンロードし、GitHub asset digest・manifest・`BUILD_INFO.json` のversion／source commit／targetを照合しました。同梱の修正・batch・回帰に関わる19ファイルもソースと照合し、Windowsの改行変換はLF正規化した一致として別に記録しています。Windows PE x86_64、Linux ELF x86_64、macOS Mach-O arm64の実行形式も一致しました。

Windows ZIPは **7,664,327 bytes**、SHA-256は次のとおりです。

`6174a26864a0613fee309d991d3ca7322f52ca23fd8508df7db6e46d50c1c1c4`

詳細は [release-validation-v0.2.4.json](release-validation-v0.2.4.json) に保存しています。内部 `BUILD_INFO.json` はnative build段階の記録であり、その後の実モデル・batch検証は上記の独立したCI証跡に記録しています。
