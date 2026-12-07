# Kotone 0.1-alpha アーキテクチャと統合インターフェース

SE 部門が管理する共通基盤（`src/kotone/`）の構成と、各部門の成果物をつなぐための取り決めです。
すべて**暫定仕様**であり、より良い方式があれば変更します（変更時はこの文書を更新）。

## 1. パッケージ構成

```text
src/kotone/
├── audio/            Kotone Audio
│   ├── io.py         WAV 読み書き（標準ライブラリ + numpy、PCM 8/16/24/32bit・float、EXTENSIBLE）
│   ├── resample.py   有理数比ポリフェーズ・リサンプラ（Kaiser 窓 sinc、遮断 0.94×ナイキスト）
│   ├── features.py   対数メル特徴量（numpy 参照実装。ML の torch 実装と数値一致させる）
│   ├── buffer.py     スレッドセーフなリングバッファ
│   ├── mic.py        マイク入力（sounddevice、任意依存）
│   └── synth.py      テスト用合成信号（人の声ではない）
├── vad.py            Kotone VAD（EnergyVAD＝暫定ベースライン / OnnxVAD / StreamingVAD）
├── asr.py            Kotone ASR（MockASR / OnnxASR / CTC 復号 / 音素→カナ）
├── prosody.py        Kotone Prosody（YIN F0・エネルギー・イントネーション・発話速度）
├── runtime/          Kotone Runtime（ONNX Runtime、モデル登録、RTF 計測）
├── data.py           JSONL マニフェストの読み込み（DE 仕様 v0.1）
├── api.py            Kotone SDK（Kotone クラス）
├── cli.py            CLI（python -m kotone / kotone）
├── studio/           Kotone Studio（標準ライブラリの HTTP サーバ + 単一 HTML）
└── _selftest.py      SE 自己テスト（python -m kotone selftest）
```

依存関係：必須は `numpy` だけです。`onnxruntime`（extra `runtime`）と `sounddevice`（extra `mic`）は、使う時点で読み込みます。

## 2. 音声と特徴量

| 項目 | 値 |
|---|---|
| 音声 | 16,000 Hz、モノラル、float32、値域 [-1, 1] |
| 特徴量 | `kotone.audio.features.log_mel(x)` → `(T, 80)` float32 |
| 特徴量パラメータ | n_fft=512、窓 400（25ms、periodic Hann）、ホップ 160（10ms）、HTK mel 0–8000Hz、80 次元、`log(max(power, 1e-10))` |
| フレーム数 | `T = 1 + len(x) // 160`（center=True、反射パディング） |

入力の正規化は `kotone.audio.ensure_16k(x, sr)` に集約しています。パス、バイト列、配列＋sr のいずれも受け付けます。

## 3. モデル交換規約（ML ↔ SE）

```text
models/<name>/
├── model.onnx           重み（Git 管理外。配布していないため各自で用意）
└── kotone_model.json    マニフェスト（Git 管理）
```

```json
{
  "task": "vad",
  "input": "features",
  "output": "prob",
  "features": {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 80, "f_min": 0.0, "f_max": 8000.0, "log_floor": 1e-10},
  "is_mock": false
}
```

| task | 入力 | 出力 | 備考 |
|---|---|---|---|
| `vad` | `features` float32 `[1, T, 80]` | `prob` float32 `[1, T]` | 10ms フレームの発話確率。T が異なる場合は線形補間して 10ms 格子に合わせる |
| `asr` | `features` float32 `[1, T, 80]` | `log_probs` float32 `[1, T', V]` | CTC、blank=0（`"blank"` で変更可）。`"vocab"` に音素リストを必須で記載 |

- `features` を省略した場合は既定値を使います。
- `"file"` で ONNX のファイル名を変更できます。
- VAD は任意で `"threshold"`（既定 0.5）と `"postprocess"` ブロックを指定できます（暫定仕様）。
  - `"postprocess": {"min_speech_ms": 150, "min_silence_ms": 200, "pad_ms": 50}`。値はミリ秒、0〜10000。
  - ブロックやキーを省略すると、括弧内の SE 既定値を使います。未知のキーや範囲外の値は読み込みエラーです。
  - 処理順はヒステリシス二値化（on=`threshold`、off=`threshold`−0.15、下限 0.05）→ `min_silence_ms` 未満の無音を結合 → `min_speech_ms` 未満の区間を除去 → 前後に `pad_ms` を付加。`min_speech_ms` はパディング前の長さで判定します。
  - `kotone.vad.detect()`・`Kotone.analyze()`・Studio はこの値を既定として使い、`detect(..., min_silence=0.5)` のように呼び出し側で明示した値が優先します。
  - 値の調整は ML が dev 分割で行います（test では調整しない）。
- ASR の音素は OpenJTalk 形式（DE の `phonemes` と同じ）を想定し、`phonemes_to_kana` でカタカナに変換します。

モデルの検索先は `models/` です（環境変数 `KOTONE_MODELS` で変更可）。登録されたモデルは `kotone models` と Studio の選択肢に自動で表示されます。
新しい接続口の動作は `kotone selftest` のダミー ONNX モデルで確認しています。

## 4. データ（DE ↔ SE/ML）

`kotone.data.read_manifest(path)` で `datasets/<name>/processed/manifests/<split>.jsonl` を読み込みます。
フィールドの定義は kotone-lab リポジトリの `datasets/MANIFEST_SPEC.md`が正本です。DE の参照ローダー `datasets/kdata/` にも直接は依存しません。

## 5. 評価（QA ↔ SE）

- QA は `kotone.audio` / `kotone.vad` / `kotone.asr` / `kotone.prosody` の公開関数を `tests/` から呼び出して検証します。
- `ASRResult.is_mock` と `VADBackend.is_mock` が真の出力は、性能評価から除外してください。
- `Kotone.analyze()` は `timings`（各段の秒数と `rtf`）を返します。精密な計測は QA の `benchmarks/kotone_bench` で行います。

## 6. 公開 API（安定化の対象）

| API | 内容 |
|---|---|
| `kotone.Kotone(vad=None, asr=None)` | `analyze(x, sr=None)` / `detect` / `transcribe` / `prosody` |
| `kotone.audio.load_audio(src, sr=None)` | `(float32 モノラル, sr)` を返す |
| `kotone.audio.resample(x, sr_in, sr_out)` | リサンプル |
| `kotone.audio.log_mel(x)` | 特徴量 |
| `kotone.vad.detect(x, sr)` | `[Segment(start, end)]` を返す |
| `kotone.vad.StreamingVAD` | `feed(chunk)` が `[("start"/"end", 秒)]` を返す |
| `kotone.asr.transcribe(x, sr, model=None)` | `ASRResult(text, phonemes, is_mock, …)` を返す |
| `kotone.prosody.analyze(x, sr)` | `ProsodyResult(f0, energy_db, voiced, summary)` を返す |
| `kotone.runtime.list_models()` / `find_model()` / `OnnxModel` | モデル登録と ONNX 推論 |

## 7. 既知の制約

- エネルギー VAD は雑音下で誤検出しやすい暫定ベースラインです。ML の小型 VAD に置き換える前提です。
- 発話速度は、エネルギー包絡のピーク数による簡易推定です。モーラ数との対応は検証していません。
- マイク入力は疑似デバイスでしか確認していません（開発機に入力デバイスがないため）。
- リサンプラは 7kHz で約 -1.2dB 減衰します（折り返し防止を優先しているため）。
- `ASRResult.confidence`（CTC の平均最大確率）は、誤った出力でも 0.9 以上になることがあり、精度の指標として使えません。
- マニフェストの `features` には、実装と同じ値（`mel: "htk"`、`window: "hann_periodic"`、`center: true`）なら記述キーを書けます。値が異なる場合は読み込みエラーになります。`task: "ctc"` は `asr` として扱います。
