# v0.2.3に向けたモデル状態・推論契約の監査

対象の基準commitは `d32bb26ea53b5010e0869b59d8984e81dbc58f24`（v0.2.2公開後の検証記録）です。AudioSRで発生した「登録済みTensorだけを置き換え、通常属性の参照が古いまま残る」種類の不具合を中心に、4モデルの呼び出し経路を確認しました。

## 新たに再現した不具合

**AudioSRのステップ数として任意の1〜200を受け付ける契約が、固定した公式DDIM実装と一致していませんでした。**

公式実装は `c = 1000 // requested_steps`、`arange(0, 1000, c) + 1` で時刻列を作ります。このため、実装が受け付けていた200通りを公式関数で実行すると、次の結果になります。

| 種類 | 件数 | 具体例 |
|---|---:|---|
| 要求どおりの件数・有効な添字 | 13 | 1、50、100、200など |
| 存在しない添字1000を参照してIndexError | 16 | 3、9、101など |
| 異常終了しないが、要求より多いステップを実行 | 171 | 49指定で50、99指定で100 |

後者では実行内容とJSONの報告値が食い違います。既定の50ステップは影響を受けません。1ステップも時刻列 `[1]` として数値上は有効です。少ないステップで良い音質になることを示す結果ではありません。

修正は既定の50を維持し、有効な13通りだけを受け付ける方法です。任意の値を丸めたり、公式のサンプリング式を変更したりしません。共通の `engines/inference_contracts.py` が早期に拒否し、GUIも有効な値を明示します。

追加した `AudioSRScheduleTests` は、単に許可リストを検査するのではなく、実際の公式関数が全200通りから導く有効集合と一致すること、全許可値のスケジュール係数が有限なこと、不具合の負例を再現できることを確認します。既存のスケール参照・encode-onlyの同値性を合わせた6試験が成功しました。

## 同じ種類の状態不整合について確認した内容

| モデル | 重み・状態の扱い | 確認結果 |
|---|---|---|
| AudioSR | assign load後に登録bufferと通常属性の参照を再接続 | 小型の実active architectureで直接保持する未登録Tensor属性は既知の `model.scale_factor` だけ。dtype変更による参照切れと既存修正による再接続も確認 |
| Apollo | 通常のstrict copy load。モデルを配置してから読み込み | RoPEのcos/sinは登録bufferで、別の古い通常属性参照を使う経路は見つからず。CPU FFT分離の式も固定forwardと一致 |
| MPASCNet | 通常のstrict copy load。モデルを配置してから読み込み | 全チャンネル共通peak、STFT、圧縮、位相、iSTFTの処理を固定した公式推論・dataset関数と照合。一致している |
| UniverSR | 通常のcopy load後、neural modelをdeviceへ配置しeval | 周波数位置埋め込みは登録buffer。変換用windowも登録parameter。推論deviceとFFT deviceを意図的に分ける経路が存在するため、neural-onlyの配置検査からtransformを除くのは妥当 |

MPASCNet・Apollo・UniverSRの28件のソース／設定ファイルを登録済みURLから取得し、全件のサイズとSHA-256を照合しました。AudioSRのスケジューラも、実行に使用した互換パッケージ内のファイルが固定した公式wheelの該当ファイルと完全一致することを確認しました。

### UniverSRのサンプルレートと帯域

アダプターの `_load_audio` は実際のTensorのレートとして48000を返します。`enhance` に渡す `input_sr = cutoff * 2` は実効帯域です。固定した公式 `enhance` は `file_sr == target_sr` の分岐を通り、要求された実効帯域へdownsampleした後48kHzへupsampleします。この経路で48000のTensorを低いレートのTensorとして読み替えていません。

`_preprocess` は波形をFFT deviceへ移してからスペクトルをneural deviceへ返し、`_postprocess` はFFT deviceで逆変換します。CPU transformをGPU modelの配置不良と誤認しないことが必要です。

### AudioSRの残りの確認点

- VAEのencode-only化は公式のEncoderと`AutoencoderKL.encode`を維持しています。decode／vocoder／post-quant-convの除外は条件用VAEの未使用の合成側だけです。
- 公式`generate_batch`はEMAのscopeを使っていません。使用する重みをEMAへ差し替えてはいません。
- HiFi-GANは重み読み込み前にweight normを除去します。実際のAudioSR生成経路はvocoderのfloat出力を直接使い、別のint16変換helperは通りません。
- 公式の出力もpeak0.5へ正規化するため、アダプター末尾の係数は入力peakに合わせる処理です。入力正規化の厳密な逆変換ではなく、局所的な音量変動は残り得ます。
- 初回batchと後続batchでは公式コードの乱数消費が異なります。現行workerは各jobでadapterを新規作成し、同じjobの設定からは同じ順序で実行するため、この事実だけを新しい本番の再現性不具合とは扱いません。

## 証拠と確認範囲

[model-state-audit.json](../engines/validation/audit-v0.2.3/model-state-audit.json) に28件の原典URL・SHA-256、200通りの実スケジューラ結果、小型AudioSRの直接Tensor属性検査、6件の回帰結果を記録しています。音源や非公開楽曲の測定値は含めていません。

この監査ではGPU実機推論や新たなフルcheckpoint推論は行っていません。4モデルのフルcheckpointのCPU動作は、別の公開CIによる検証です。また、小型モデルの直接属性検査は、全ての容器内参照・実行後キャッシュ・未使用の学習用クラスを網羅する証明ではありません。未検出を無欠陥の保証にはしません。

## 一次資料

- [AudioSR 0.0.7固定wheel](https://files.pythonhosted.org/packages/7e/12/e53ffbe19d52d544ab7bcc4f1e0a691fd6ed5e4dc342ebc5a30fcbe519bf/audiosr-0.0.7-py3-none-any.whl)
- [Apolloの固定forward](https://github.com/JusperLee/Apollo/blob/e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6/look2hear/models/apollo.py)
- [MPASCNetの固定推論](https://github.com/xinghour/MPASCNet/blob/93a6bbf527d91710a65b49c01679d08af7bea387/inference.py)
- [MPASCNetのSTFT/iSTFT](https://github.com/xinghour/MPASCNet/blob/93a6bbf527d91710a65b49c01679d08af7bea387/data/dataset.py)
- [UniverSRの固定推論](https://github.com/woongzip1/UniverSR/blob/d8636623fe0c0704296239c1d3d3c5b911ecb2e0/universr/inference.py)
- [UniverSRのSTFT変換](https://github.com/woongzip1/UniverSR/blob/d8636623fe0c0704296239c1d3d3c5b911ecb2e0/universr/utils/spectral_ops.py)
