<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-dark.png">
    <img alt="Kotone — Be light. ローカルの CPU で動く日本語音声AI基盤" src="docs/assets/brand/banner-light.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-F0522D"></a>
  <img alt="Stage: 0.1-alpha" src="https://img.shields.io/badge/stage-0.1--alpha-F5A623">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-111111">
</p>

<p align="center"><a href="README.md">English</a> · <a href="#クイックスタート">クイックスタート</a> · <a href="docs/architecture.md">設計</a> · <a href="sdk/python/README.md">Python SDK</a> · <a href="https://github.com/ino-shun-oo/kotone-lab">kotone-lab</a></p>

Kotone は、ローカルの CPU だけで動く日本語音声のオープンなツールキットです。クラウドも GPU も使いません。ファイルやマイクから音声を読み、発話の始まりと終わりを見つけ、声の高さと抑揚を測ります。モデルを接続すれば、音素とカナを認識します。スマートフォンや Raspberry Pi でも動く軽さを設計目標にしています。

> [!IMPORTANT]
> Kotone は 0.1-alpha の実験段階のソフトウェアです。既定の VAD は暫定ベースライン（エネルギー閾値）、既定の ASR はモックです。その結果には `is_mock` が付き、性能の評価には使えません。

> [!NOTE]
> **学習済みモデルの重みは配布していません。** 重みがなくても動き、自分で用意した ONNX モデルを接続できます（[モデル](#モデル)を参照）。学習コード・データ取得スクリプト・ベンチマークは [kotone-lab](https://github.com/ino-shun-oo/kotone-lab) にあります。

## しくみ

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/pipeline-dark.png">
  <img alt="マイクまたは WAV の音声を 16kHz に変換し、対数メル特徴量にする。VAD が発話区間を見つけ、音素認識と韻律解析がその区間で動く。結果は Python SDK・コマンドライン・Kotone Studio に届く。ONNX モデルは kotone_model.json で接続する。" src="docs/assets/brand/pipeline-light.png" width="100%">
</picture>

| モジュール | 状態 | 内容 |
| --- | --- | --- |
| Kotone Audio | 動作 | WAV 読み書き（PCM 8/16/24/32bit・float）、ポリフェーズリサンプリング、リングバッファ、マイク入力、80 次元対数メル特徴量 |
| Kotone VAD | 暫定 | 暫定ベースライン（エネルギー閾値）、ストリーミング検出（開始・終了イベント）、ONNX モデル接続口 |
| Kotone ASR | モック | CTC 貪欲復号・音素→カナ変換、ONNX モデル接続口。モデルがなければモックが応答 |
| Kotone Prosody | 動作 | F0（YIN）、エネルギー、文末の上昇・下降、発話速度の簡易推定 |
| Kotone Runtime | 動作 | ONNX Runtime による CPU 推論、モデル登録（`kotone_model.json`）、実時間係数（RTF） |
| Kotone SDK | 動作 | Python API：`from kotone import Kotone` |
| Kotone Studio | 動作 | ローカル Web UI：波形・発話区間・F0 の表示、ブラウザ録音 |

共通仕様：16kHz・モノラル・PCM、内部 float32、80 次元対数メル（窓 25ms、ホップ 10ms）、モデルは ONNX。

## 状況 · 2026年12月7日

| | 結果 | 根拠 |
| --- | --- | --- |
| **ソフトウェアで確認** | Windows 11・Python 3.13 で、自己診断 13 項目と実行環境のテスト 11 件が通る。WAV 入出力、リサンプリング、特徴量、ストリーミング VAD、F0、カナ変換、ONNX 接続口、API、Studio を含む | `kotone selftest` · [tests/runtime](tests/runtime/) |
| **研究用モデルで測定** | 217 万パラメータの音素認識モデルが、FLEURS 日本語テスト 648 件で音素誤り率 0.459（95% 信頼区間 0.451–0.466）、Ryzen 5 5500 で RTF 約 0.006（1 回測定）。1.4 万パラメータの VAD が synth_vad テスト 150 件（FLEURS 音声に雑音・残響を合成、自動ラベル）でフレーム F1 0.965（区間 F1 0.486）。参照は自動ラベルで、正解ラベルではない。これらの重みは配布していない | [kotone-lab のベンチマーク](https://github.com/ino-shun-oo/kotone-lab/tree/main/benchmarks/results) |
| **未確認** | マイク入力は実機で未確認。研究用音素モデルの認識文はまだ実用にならない。Android と Raspberry Pi では未確認。発話速度の推定は未検証 | — |

各記録に、測定環境・ソフトウェアのバージョン・テストセットの版・モデルファイルのハッシュを記載しています。

## クイックスタート

Python 3.11 以上と [uv](https://docs.astral.sh/uv/) が必要です。

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv -e ".[runtime,mic,dev]"
```

以下は Linux・macOS のパスです。Windows では `.venv\Scripts\kotone` を使います。

```sh
.venv/bin/kotone selftest            # 動作確認（合成音声を使うので音声ファイルは不要）
.venv/bin/kotone demo demo.wav       # デモ用の合成音声を作る
.venv/bin/kotone analyze demo.wav    # 発話区間・認識結果・韻律を JSON で表示
.venv/bin/kotone studio              # ローカル Web UI を開く
```

Python から：

```python
from kotone import Kotone

k = Kotone()                         # 暫定ベースライン VAD ＋ モック ASR
r = k.analyze("demo.wav")
print(r.segments, r.prosody.summary, r.timings["rtf"])
```

コマンド一覧：`info` `models` `demo` `convert` `features` `vad` `asr` `prosody` `analyze` `devices` `record` `listen` `studio` `selftest`。`kotone <command> -h` で詳細を表示します。

## モデル

ONNX モデルとマニフェストを `models/<name>/` に置きます。

```text
models/<name>/
├── model.onnx
└── kotone_model.json
```

`Kotone(vad="<name>")`・`Kotone(asr="<name>")` で使え、`kotone models` に表示されます。マニフェストの形式・テンソルの形・区間化の設定は [docs/architecture.md](docs/architecture.md) にあります。別のフォルダを使う場合は環境変数 `KOTONE_MODELS` を設定します。

`model.onnx` のないモデルを指定するとエラーで終了します。暫定ベースラインやモックへ黙って切り替えることはしません。

## ドキュメント

| 目的 | 参照先 |
| --- | --- |
| Python から使う | [Python SDK](sdk/python/README.md) · [サンプル](sdk/python/examples/) |
| 全体の構成 | [設計](docs/architecture.md) |
| 学習・データ・ベンチマーク | [kotone-lab](https://github.com/ino-shun-oo/kotone-lab) |

## コントリビューション

不具合の報告・提案・プルリクエストを [GitHub Issues](../../issues) で受け付けています。先に [CONTRIBUTING.md](CONTRIBUTING.md) を読んでください。0.1-alpha のため、インターフェースは変わることがあります。

## ライセンス

コードは [Apache License 2.0](LICENSE) です。モデルの重みとデータセットに由来するものは、このライセンスの対象外です。「Kotone」の名称とロゴも、このライセンスの対象外です。
