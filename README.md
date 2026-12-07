# Kotone — Be light.

ローカルの CPU だけで動く、軽量な日本語音声AI基盤です。

> **ステータス：0.1-alpha（実験段階）。** 既定の VAD は**暫定ベースライン（エネルギー閾値）**、既定の ASR は**モック**です。
> 学習済みモデルの重みは配布していません（下記「モデルの重み」）。モック・暫定ベースラインの出力を性能評価に使わないでください。

学習コード・データ取得スクリプト・ベンチマークは別リポジトリ `kotone-lab` にあります。

## できること（0.1-alpha 時点）

| モジュール | 状態 | 内容 |
|---|---|---|
| Kotone Audio | 動作 | WAV 読み書き（PCM 8/16/24/32bit・float）、ポリフェーズリサンプリング、リングバッファ、マイク入力、対数メル特徴量 |
| Kotone VAD | 暫定 | エネルギー VAD（暫定ベースライン）、ストリーミング VAD（発話開始・終了イベント）、ONNX モデル接続口 |
| Kotone ASR | モック | CTC 貪欲復号・音素→カナ変換、ONNX モデル接続口。モデル未接続時はモックが応答 |
| Kotone Prosody | 動作 | F0（YIN）、エネルギー、文末イントネーション（上昇・下降）、発話速度の簡易推定 |
| Kotone Runtime | 動作 | ONNX Runtime による CPU 推論、モデル登録（`kotone_model.json`）、RTF 計測 |
| Kotone SDK | 動作 | Python API（`from kotone import Kotone`） |
| Kotone Studio | 動作 | ローカル Web UI（波形・VAD・F0 の可視化、ブラウザ録音） |

## セットアップ

前提：Python 3.11 以上（開発は Windows 11・Python 3.13）、[uv](https://docs.astral.sh/uv/)。

```powershell
uv venv --python 3.13 .venv
```

```powershell
uv pip install --python .venv -e ".[runtime,mic,dev]"
```

## 使い方

```powershell
.venv\Scripts\kotone selftest
```

```powershell
.venv\Scripts\kotone demo demo.wav
```

```powershell
.venv\Scripts\kotone analyze demo.wav
```

```powershell
.venv\Scripts\kotone studio
```

主なコマンド：`info` / `models` / `demo` / `convert` / `features` / `vad` / `asr` / `prosody` / `analyze` / `devices` / `record` / `listen` / `studio` / `selftest`。
`kotone <command> -h` で詳細を表示します。

Python から：

```python
from kotone import Kotone

k = Kotone()                      # 既定：エネルギー VAD（暫定）＋モック ASR
r = k.analyze("sample.wav")
print(r.segments, r.prosody.summary, r.timings["rtf"])

k = Kotone(vad="my_vad", asr="my_asr")   # models/<name>/ に置いた ONNX モデルを使う
```

詳しくは [sdk/python/README.md](sdk/python/README.md) と [docs/architecture.md](docs/architecture.md) を参照してください。

## モデルの重み

学習済みモデルの重み（`model.onnx`）は配布していません。

- モデルを指定しなければ、暫定バックエンド（エネルギー VAD・mock ASR）で動きます。その結果は `is_mock` が真になり、性能の評価には使えません。
- 自分で用意した ONNX モデルを使う場合は、`models/<name>/` に `model.onnx` と `kotone_model.json` を置きます。契約は [docs/architecture.md](docs/architecture.md) の §3 を参照してください（置き場所は環境変数 `KOTONE_MODELS` で変更可）。
- `kotone models` で登録済みのモデルと重みの有無を確認できます。重みのないモデルを指定すると、エラーで終了します（暫定バックエンドへ黙って切り替えることはしません）。

## 共通仕様（暫定）

音声 16kHz・モノラル・PCM、内部 float32。特徴量は 80 次元対数メル（窓 25ms、ホップ 10ms）。
モデル交換形式は ONNX。CPU 推論が必須で、GPU は任意。

## ディレクトリ構成

| パス | 用途 |
|---|---|
| `src/kotone/` | Kotone 本体（Audio / VAD / ASR / Prosody / Runtime / SDK / CLI / Studio） |
| `sdk/` | SDK の説明とサンプル |
| `docs/` | ドキュメント |
| `tools/` | 開発補助ツール |

## ライセンス

コードは [Apache License 2.0](LICENSE) です。

モデルの重みとデータに由来するものは、このライセンスの対象外です。
