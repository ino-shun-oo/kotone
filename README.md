<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/banner-dark.png">
    <img alt="Kotone — Be light. A Japanese speech AI toolkit that runs on a local CPU" src="docs/assets/brand/banner-light.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-F0522D"></a>
  <img alt="Stage: 0.1-alpha" src="https://img.shields.io/badge/stage-0.1--alpha-F5A623">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-111111">
</p>

<p align="center"><a href="README.ja.md">日本語</a> · <a href="#quick-start">Quick start</a> · <a href="docs/architecture.md">Architecture</a> · <a href="sdk/python/README.md">Python SDK</a> · <a href="https://github.com/ino-shun-oo/kotone-lab">kotone-lab</a></p>

Kotone is an open toolkit for Japanese speech that runs on a local CPU, with no cloud service and no GPU. It reads audio from a file or a microphone, finds where speech starts and ends, measures pitch and intonation, and decodes phonemes into kana when you plug in a model. Keeping it light enough for phones and a Raspberry Pi is the design goal.

> [!IMPORTANT]
> Kotone is experimental software at 0.1-alpha. Out of the box, voice activity detection is a provisional energy baseline and speech recognition is a mock. Their results are marked `is_mock` and must not be used to judge performance.

> [!NOTE]
> **Trained model weights are not distributed.** Kotone runs without them, and you can plug in your own ONNX models (see [Models](#models)). Training code, data scripts and benchmarks live in [kotone-lab](https://github.com/ino-shun-oo/kotone-lab).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/pipeline-dark.png">
  <img alt="Audio from a microphone or WAV file is resampled to 16 kHz and turned into log-mel features. Voice activity detection finds speech segments; phoneme recognition and prosody analysis run on them. Results reach the Python SDK, the command line and Kotone Studio. ONNX models plug in through kotone_model.json." src="docs/assets/brand/pipeline-light.png" width="100%">
</picture>

| Module | State | What it does |
| --- | --- | --- |
| Kotone Audio | Working | WAV read/write (PCM 8/16/24/32-bit, float), polyphase resampling, ring buffer, microphone input, 80-band log-mel features |
| Kotone VAD | Provisional | Energy baseline, streaming detection with start/end events, ONNX model interface |
| Kotone ASR | Mock | CTC greedy decoding and phoneme-to-kana conversion, ONNX model interface. Without a model, a mock answers |
| Kotone Prosody | Working | F0 (YIN), energy, sentence-final rise or fall, rough speaking rate |
| Kotone Runtime | Working | CPU inference with ONNX Runtime, model registry (`kotone_model.json`), real-time factor |
| Kotone SDK | Working | Python API: `from kotone import Kotone` |
| Kotone Studio | Working | Local web UI: waveform, speech segments and F0, browser recording |

Shared format: 16 kHz mono PCM, float32 inside, 80-band log-mel (25 ms window, 10 ms hop), ONNX for models.

## Status · 7 December 2026

| | Result | Evidence |
| --- | --- | --- |
| **Verified in software** | 13 self-test checks and 11 runtime tests pass on Windows 11 with Python 3.13. They cover WAV I/O, resampling, features, streaming VAD, F0, kana conversion, the ONNX interface, the API and Studio | `kotone selftest` · [tests/runtime](tests/runtime/) |
| **Measured with research models** | A 2.17M-parameter phoneme model reached a phoneme error rate of 0.285 (95% CI 0.279–0.292) on 648 FLEURS Japanese test clips, at a real-time factor of about 0.005 on a Ryzen 5 5500 CPU (single-pass measurement). A 14k-parameter VAD reached frame F1 0.965 (segment F1 0.486) on 150 synth_vad test clips (FLEURS speech mixed with noise and reverb; automatic labels). References are automatic labels, not gold. These weights are not distributed | [kotone-lab benchmarks](https://github.com/ino-shun-oo/kotone-lab/tree/main/benchmarks/results) |
| **Open** | Microphone input has not been tested on hardware. Transcripts from the research phoneme model are not yet usable. Android and Raspberry Pi have not been tried. The speaking-rate estimate is unvalidated | — |

Each record states its setup: hardware, software versions, test-set version and model file hashes.

## Quick start

Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv -e ".[runtime,mic,dev]"
```

The commands below use the Linux and macOS path. On Windows, use `.venv\Scripts\kotone`.

```sh
.venv/bin/kotone selftest            # check the install (synthetic audio, no file needed)
.venv/bin/kotone demo demo.wav       # write a synthetic demo clip
.venv/bin/kotone analyze demo.wav    # speech segments, transcript and prosody as JSON
.venv/bin/kotone studio              # open the local web UI
```

From Python:

```python
from kotone import Kotone

k = Kotone()                         # energy baseline VAD + mock ASR
r = k.analyze("demo.wav")
print(r.segments, r.prosody.summary, r.timings["rtf"])
```

All commands: `info` `models` `demo` `convert` `features` `vad` `asr` `prosody` `analyze` `devices` `record` `listen` `studio` `selftest`. Run `kotone <command> -h` for details.

## Models

Put an ONNX model and its manifest in `models/<name>/`:

```text
models/<name>/
├── model.onnx
└── kotone_model.json
```

Then `Kotone(vad="<name>")` or `Kotone(asr="<name>")` uses it, and `kotone models` lists it. The manifest format, tensor shapes and segmentation settings are in [docs/architecture.md](docs/architecture.md). Set `KOTONE_MODELS` to look in another folder.

Asking for a model whose `model.onnx` is missing stops with an error. Kotone does not switch to the baseline or the mock silently.

## Documentation

| For | Read |
| --- | --- |
| Using it from Python | [Python SDK](sdk/python/README.md) · [examples](sdk/python/examples/) |
| How it fits together | [Architecture](docs/architecture.md) |
| Training, data and benchmarks | [kotone-lab](https://github.com/ino-shun-oo/kotone-lab) |

## Contributing

Bug reports, ideas and pull requests are welcome through [GitHub Issues](../../issues). Read [CONTRIBUTING.md](CONTRIBUTING.md) first. Kotone is at 0.1-alpha, so interfaces may still change.

## License

Kotone's code is licensed under the [Apache License 2.0](LICENSE). Model weights and material derived from datasets are not covered by it. The name "Kotone" and the Kotone logo are not covered by the license either.
