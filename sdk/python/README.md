# Kotone Python SDK（0.1-alpha）

Kotone の Python API は `src/kotone/` のパッケージそのものです。このディレクトリには説明とサンプルを置いています。

## インストール

```powershell
uv pip install --python .venv -e ".[runtime,mic]"
```

## 基本

```python
from kotone import Kotone

k = Kotone()                              # 既定：エネルギー VAD（暫定）＋モック ASR
r = k.analyze("voice.wav")                # パス・WAV バイト列・(配列, sr) のいずれも可
for seg in r.segments:
    print(f"{seg.start:.2f}–{seg.end:.2f}s")
print(r.transcript.text, r.transcript.is_mock)
print(r.prosody.summary)                  # F0 中央値・範囲・文末イントネーション・発話速度（簡易）
print(r.timings)                          # 各段の処理秒数と RTF
```

## モジュール単位

```python
from kotone.audio import load_audio, resample, log_mel
from kotone import vad, asr, prosody

x, sr = load_audio("voice.wav")
x16 = resample(x, sr, 16000)
feats = log_mel(x16)                      # (T, 80)
segs = vad.detect(x16, 16000)
res = asr.transcribe(x16, 16000, model="phoneme_ctc")   # models/phoneme_ctc/ がある場合
pr = prosody.analyze(x16, 16000)
```

## ストリーミング（発話開始・終了の検出）

```python
from kotone.audio.mic import MicStream
from kotone.vad import StreamingVAD

sv = StreamingVAD(end_silence=0.5)
with MicStream(chunk_ms=100) as mic:
    for chunk in mic.chunks():
        for event, t in sv.feed(chunk):
            print(event, t)
```

## 独自モデルへの差し替え

`models/<name>/` に `model.onnx` と `kotone_model.json` を置くと、`Kotone(vad="<name>")` / `Kotone(asr="<name>")` で使えます。
規約は [docs/architecture.md](../../docs/architecture.md) §3 を参照してください。

## サンプル

- [examples/quickstart.py](examples/quickstart.py)：合成音声の作成、解析、結果の表示
- [examples/stream_file.py](examples/stream_file.py)：WAV ファイルを 100ms ずつ流して、ストリーミング VAD を試す
