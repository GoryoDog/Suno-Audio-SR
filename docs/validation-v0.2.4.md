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

CI実行結果・公開assetの照合・byte保持したJSONの証跡は、公開完了後にここへ追記します。hosted CIのモデル処理はCPUです。Radeon実機、実オーディオデバイス、主観的な改善や処理順の最適性を検証したとは扱いません。
