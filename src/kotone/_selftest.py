"""SE 部門の自己テスト（`python -m kotone selftest`）。

tests/ は QA 部門の担当領域のため、SE の動作確認はパッケージ内に置く。
合成信号のみを使用し、外部データ・ネットワークは使わない。
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

RESULTS: list[tuple[str, bool, str]] = []


def check(name):
    def deco(fn):
        def run():
            t = time.perf_counter()
            try:
                msg = fn() or ""
                RESULTS.append((name, True, f"{msg} ({(time.perf_counter() - t) * 1000:.0f} ms)"))
            except _Skip as e:
                RESULTS.append((name, True, f"SKIP: {e}"))
            except Exception as e:
                RESULTS.append((name, False, f"{e.__class__.__name__}: {e}\n{traceback.format_exc()}"))
        run.__name__ = name
        return run
    return deco


class _Skip(Exception):
    pass


def _sine(f, sr, dur=1.0, amp=0.5):
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


@check("wav: 16bit/24bit/float の読み書き")
def t_wav():
    from .audio.io import read_wav, write_wav

    x = _sine(440, 16000, 0.2)
    b = io.BytesIO(); write_wav(b, x, 16000)
    y, sr = read_wav(b.getvalue())
    assert sr == 16000 and y.size == x.size and np.abs(y - x).max() < 1e-4
    b = io.BytesIO(); write_wav(b, np.stack([x, -x], 1), 22050, "FLOAT")
    y, sr = read_wav(b.getvalue(), mono=False)
    assert sr == 22050 and y.shape == (x.size, 2) and np.allclose(y[:, 1], -x)
    # 24bit PCM を手組みして読む
    import struct
    v = (x * 8388607).astype(np.int32)
    raw = b"".join(struct.pack("<i", int(s))[:3] for s in v)
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 48000, 3, 24)
    data = b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    y, _ = read_wav(data)
    assert np.abs(y - x).max() < 1e-5
    return "OK"


@check("resample: 44.1k/48k/8k → 16k の周波数・振幅保存")
def t_resample():
    from .audio.resample import resample

    msgs = []
    for sr in (44100, 48000, 8000, 22050):
        x = _sine(1000, sr, 1.0)
        t = time.perf_counter()
        y = resample(x, sr, 16000)
        dt = time.perf_counter() - t
        assert abs(y.size - 16000) <= 1, y.size
        core = y[800:-800]
        spec = np.abs(np.fft.rfft(core * np.hanning(core.size)))
        peak = np.argmax(spec) * 16000 / core.size
        assert abs(peak - 1000) < 5, peak
        amp = np.sqrt(2) * core.std()
        assert abs(amp - 0.5) < 0.01, amp
        msgs.append(f"{sr}:{dt * 1000:.0f}ms")
    # 帯域外成分の除去（20kHz → 16k ではほぼ消える）
    y = resample(_sine(7900, 48000) + _sine(12000, 48000), 48000, 16000)
    spec = np.abs(np.fft.rfft(y[800:-800]))
    f = np.fft.rfftfreq(y[800:-800].size, 1 / 16000)
    alias = spec[(f > 3500) & (f < 4500)].max() / spec.max()
    assert alias < 0.01, alias
    # 出力ナイキスト（8kHz）より上の成分の減衰（QA-BUG-001）
    for fs, ff, need in ((48000, 10000, 60), (48000, 8500, 35), (44100, 9000, 60)):
        z = resample(_sine(ff, fs), fs, 16000)[1600:-1600]
        att = 20 * np.log10((0.5 / np.sqrt(2)) / (np.sqrt(np.mean(z ** 2)) + 1e-12))
        assert att > need, (fs, ff, att)
    return "1秒の変換時間 " + ", ".join(msgs)


@check("features: log-mel の形状とフレーム数")
def t_features():
    from .audio.features import log_mel, mel_filterbank

    for n in (0, 100, 16000, 16123):
        f = log_mel(np.zeros(n, np.float32) + 1e-3)
        assert f.shape == (1 + n // 160, 80), (n, f.shape)
    fb = mel_filterbank(16000, 512, 80, 0.0, 8000.0)
    assert fb.shape == (80, 257) and (fb.sum(1) > 0).all()
    # 1kHz の正弦波は 1kHz 付近の mel バンドが最大
    f = log_mel(_sine(1000, 16000))
    hz = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 82)[1:-1] / 2595) - 1)
    assert abs(hz[f.mean(0).argmax()] - 1000) < 80
    return "OK"


@check("buffer: リングバッファの順序・溢れ")
def t_buffer():
    from .audio.buffer import RingBuffer

    r = RingBuffer(10)
    r.write(np.arange(6)); r.write(np.arange(6, 13))
    assert len(r) == 10 and r.dropped == 3
    assert np.array_equal(r.read(4), [3, 4, 5, 6]) and len(r) == 6
    assert r.read_exact(7) is None and np.array_equal(r.read_exact(6), [7, 8, 9, 10, 11, 12])
    r.write(np.arange(25))
    assert np.array_equal(r.peek(), np.arange(15, 25))
    return "OK"


@check("mic: 疑似デバイス（48kHz コールバック）→ 16kHz チャンク")
def t_mic():
    from .audio.mic import MicStream

    m = MicStream(chunk_ms=100)
    m._dev_sr = 48000
    m._stream = object()  # 実デバイスの代わり（chunks() の継続条件のみ使用）
    x = _sine(440, 48000, 1.0)
    for i in range(0, x.size, 2400):  # 50ms ブロック
        m._callback(x[i:i + 2400, None], 2400, None, None)
    got = []
    for c in m.chunks(timeout=0.05):
        got.append(c)
        if len(got) == 9:
            break
    y = np.concatenate(got)
    assert all(c.size == 1600 for c in got)
    spec = np.abs(np.fft.rfft(y[400:])); peak = spec.argmax() * 16000 / y[400:].size
    assert abs(peak - 440) < 10, peak
    # ブロック入力でも一括変換と一致する（境界の不連続がない）
    from .audio.resample import StreamResampler, resample

    z = np.random.default_rng(2).standard_normal(44100).astype(np.float32)
    rs = StreamResampler(44100, 16000)
    out = [rs.push(z[i:i + 2205]) for i in range(0, z.size, 2205)] + [rs.flush()]
    assert np.abs(np.concatenate(out) - resample(z, 44100, 16000)).max() < 1e-5
    return "OK（実マイクでは未確認）"


def _iou(pred, truth, total, hop=0.01):
    n = int(total / hop) + 1
    a = np.zeros(n, bool); b = np.zeros(n, bool)
    for s, e in pred: a[int(s / hop):int(e / hop)] = True
    for s, e in truth: b[int(s / hop):int(e / hop)] = True
    return (a & b).sum() / max((a | b).sum(), 1)


@check("vad: エネルギー VAD（暫定）で合成信号の区間を検出")
def t_vad():
    from .audio.synth import demo_signal
    from .vad import detect

    y, truth = demo_signal(noise_db=-45)
    segs = detect(y, 16000)
    pred = [s.to_list() for s in segs]
    assert len(pred) == len(truth), (pred, truth)
    iou = _iou(pred, truth, y.size / 16000)
    assert iou > 0.85, iou
    # 無音のみ → 区間なし
    assert detect(np.zeros(16000, np.float32), 16000) == []
    return f"区間 {len(pred)}/{len(truth)}、フレーム IoU {iou:.3f}（合成信号での動作確認であり性能評価ではない）"


@check("vad: ストリーミング（100ms チャンク）の開始・終了イベント")
def t_stream():
    from .audio.synth import demo_signal
    from .vad import StreamingVAD

    y, truth = demo_signal(noise_db=-45)
    sv = StreamingVAD(end_silence=0.3)
    ev = []
    t = time.perf_counter()
    for i in range(0, y.size, 1600):
        ev += sv.feed(y[i:i + 1600])
    dt = time.perf_counter() - t
    starts = [t for e, t in ev if e == "start"]; ends = [t for e, t in ev if e == "end"]
    assert len(starts) == len(truth) and len(ends) == len(truth), ev
    err = max(max(abs(s - a), abs(e - b)) for (a, b), s, e in zip(truth, starts, ends))
    assert err < 0.08, (ev, truth)
    # 文脈長（1秒）より長い発話を途中で切らない・全区間発話も検出する
    from .audio.synth import vowel
    from .vad import detect

    z = np.zeros(8000, np.float32)
    long = np.concatenate([z, vowel(4.0, 150, 110, "o"), z, z])
    sv2, ev2 = StreamingVAD(end_silence=0.3), []
    for i in range(0, long.size, 1600):
        ev2 += sv2.feed(long[i:i + 1600])
    ev2 += sv2.flush()
    assert [e for e, _ in ev2] == ["start", "end"] and abs(ev2[1][1] - 4.5) < 0.08, ev2
    assert len(detect(vowel(2.0, 150, 150, "a"), 16000)) == 1
    return f"境界誤差 最大 {err * 1000:.0f} ms、4秒発話も分割なし、処理 RTF {dt / (y.size / 16000):.4f}"


@check("prosody: YIN の F0 推定精度（正弦波・調波音）")
def t_f0():
    from .audio.synth import vowel
    from .prosody import yin_f0

    errs = []
    for f in (80, 120, 200, 310, 450):
        for x in (_sine(f, 16000, 0.5), vowel(0.5, f, f, "a")):
            f0, _ = yin_f0(x)
            mid = f0[10:-10]
            assert (mid > 0).mean() > 0.95, f
            errs.append(np.abs(mid - f).max() / f)
    f0, _ = yin_f0(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1)
    assert (f0 > 0).mean() < 0.2
    return f"最大相対誤差 {max(errs) * 100:.2f}%"


@check("prosody: 上昇調・下降調の判定")
def t_intonation():
    from .audio.synth import vowel
    from .prosody import analyze

    up = analyze(vowel(0.8, 150, 250, "a"), 16000).summary
    dn = analyze(vowel(0.8, 220, 140, "o"), 16000).summary
    assert up["final_intonation"] == "rise" and dn["final_intonation"] == "fall", (up, dn)
    return f"rise {up['final_slope_st_per_s']} / fall {dn['final_slope_st_per_s']} 半音/s"


@check("asr: モックと CTC 復号・音素→カナ変換")
def t_asr():
    from .asr import ctc_greedy, phonemes_to_kana, transcribe

    r = transcribe(np.zeros(16000, np.float32), 16000)
    assert r.is_mock and r.text.startswith("[MOCK]")
    vocab = ["<blank>", "k", "o", "N", "n", "i", "ch", "w", "a"]
    seq = [1, 1, 0, 2, 3, 0, 4, 5, 5, 6, 5, 0, 7, 8]
    lp = np.log(np.full((len(seq), len(vocab)), 1e-3)); lp[np.arange(len(seq)), seq] = 0
    ph, _ = ctc_greedy(lp, vocab)
    assert ph == ["k", "o", "N", "n", "i", "ch", "i", "w", "a"], ph
    assert phonemes_to_kana(ph) == "コンニチワ", phonemes_to_kana(ph)
    cases = {"r e N a i": "レンアイ", "ky o o t o": "キョオト", "t o cl t e": "トッテ", "sh I k a": "シカ",
             "pau gy u u ny u u pau": "ギュウニュウ", "t i: d i": "", "f a i r u": "ファイル", "w o": "ヲ"}
    for p, want in cases.items():
        if want:
            got = phonemes_to_kana(p.split())
            assert got == want, (p, got, want)
    return "OK"


@check("runtime: ONNX モデルの登録・読込・推論（ダミーモデル）")
def t_onnx():
    try:
        import onnx  # noqa: F401
        from onnx import TensorProto, helper
    except Exception:
        raise _Skip("onnx パッケージなし（モデル作成のみ不可。推論は onnxruntime で可能）")
    from .api import Kotone
    from .runtime import available_providers, list_models

    if not available_providers():
        raise _Skip("onnxruntime なし")
    tmp = Path(tempfile.mkdtemp(prefix="kotone_selftest_", dir=_tmpdir()))
    # VAD ダミー：mel 平均 → (x - c) * s → Sigmoid  … [1,T,80] → [1,T]
    nodes = [helper.make_node("ReduceMean", ["features", "axes"], ["m"], keepdims=0),
             helper.make_node("Sub", ["m", "c"], ["d"]), helper.make_node("Mul", ["d", "s"], ["z"]),
             helper.make_node("Sigmoid", ["z"], ["prob"])]
    inits = [helper.make_tensor("axes", TensorProto.INT64, [1], [2]), helper.make_tensor("c", TensorProto.FLOAT, [], [-9.0]),
             helper.make_tensor("s", TensorProto.FLOAT, [], [2.0])]
    g = helper.make_graph(nodes, "vad_dummy", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, "T", 80])],
                          [helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, "T"])], inits)
    _save(tmp / "dummy_vad", helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)]), {"task": "vad", "output": "prob", "is_mock": True, "threshold": 0.5, "postprocess": {"pad_ms": 0}})
    # ASR ダミー：線形写像 → LogSoftmax  … [1,T,80] → [1,T,V]
    vocab = ["<blank>", "a", "i", "u"]
    w = np.random.default_rng(0).standard_normal((80, len(vocab))).astype(np.float32) * 0.1
    nodes = [helper.make_node("MatMul", ["features", "W"], ["h"]), helper.make_node("LogSoftmax", ["h"], ["log_probs"], axis=-1)]
    g = helper.make_graph(nodes, "asr_dummy", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, "T", 80])],
                          [helper.make_tensor_value_info("log_probs", TensorProto.FLOAT, [1, "T", len(vocab)])],
                          [helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist())])
    _save(tmp / "dummy_asr", helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)]),
          {"task": "ctc", "output": "log_probs", "vocab": vocab, "is_mock": True,
           # ML 形式のマニフェスト（記述キー mel / window / center を含む）
           "features": {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 80,
                        "f_min": 0.0, "f_max": 8000.0, "log_floor": 1e-10, "mel": "htk", "window": "hann_periodic", "center": True}})
    ms = {m.name: m for m in list_models(tmp)}
    assert set(ms) == {"dummy_vad", "dummy_asr"} and all(m.has_weights for m in ms.values())
    from .audio.synth import demo_signal

    y, truth = demo_signal()
    try:
        k = Kotone(vad=str(tmp / "dummy_vad"), asr=str(tmp / "dummy_asr"))
        r = k.analyze(y, 16000)
        del k
        # postprocess ブロック：マニフェストの値が既定になり、呼び出し側の明示指定が優先する
        from .vad import OnnxVAD, detect, parse_postprocess, probs_to_segments

        be = OnnxVAD(str(tmp / "dummy_vad"))
        assert be.postprocess == {"pad": 0.0}, be.postprocess
        y2 = np.concatenate([np.zeros(16000, np.float32), y, np.zeros(16000, np.float32)])  # 前後に完全無音
        a, b = detect(y2, 16000, model=be), detect(y2, 16000, model=be, pad=0.05)
        pr, total = be.frame_probs(y2), y2.size / 16000
        assert list(a) == probs_to_segments(pr, threshold=0.5, pad=0.0, total=total)
        assert list(b) == probs_to_segments(pr, threshold=0.5, pad=0.05, total=total)
        assert list(a) != list(b)  # pad の違いが結果に現れる（マニフェスト値が使われていることの確認）
        del be
        for bad in ({"pad": 50}, {"pad_ms": -1}, {"pad_ms": "50"}, [50]):
            try:
                parse_postprocess(bad, "x")
                raise AssertionError(f"不正な postprocess を受理: {bad!r}")
            except ValueError:
                pass
        assert parse_postprocess({"min_speech_ms": 150, "min_silence_ms": 200}) == {"min_speech": 0.15, "min_silence": 0.2}
    finally:
        import gc
        import shutil

        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    assert r.vad_probs.shape[0] == 1 + y.size // 160
    assert r.backends["vad"] == "onnx:dummy_vad" and r.transcript is not None and r.transcript.model == "onnx:dummy_asr"
    return f"区間 {len(r.segments)}、RTF {r.timings['rtf']:.4f}（ダミーモデル：出力に意味はない）"


def _save(d: Path, model, manifest: dict):
    import onnx

    d.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(d / "model.onnx"))
    (d / "kotone_model.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _tmpdir() -> str:
    from .runtime import project_root

    p = project_root() / ".tmp"
    p.mkdir(exist_ok=True)
    return str(p)


@check("api: Kotone.analyze の一括処理と RTF（既定バックエンド）")
def t_api():
    from .api import Kotone
    from .audio.synth import demo_signal

    y, _ = demo_signal()
    r = Kotone().analyze(y, 16000)
    d = r.to_dict(tracks=True)
    json.dumps(d, ensure_ascii=False)
    assert d["backends"]["asr_is_mock"] and d["backends"]["vad_is_mock"]
    long = np.tile(y, 15)  # 約 60 秒
    t = time.perf_counter(); r2 = Kotone().analyze(long, 16000); dt = time.perf_counter() - t
    return f"4秒: RTF {r.timings['rtf']:.4f} / 60秒: {dt:.2f}s, RTF {dt / (long.size / 16000):.4f}"


@check("studio: HTTP API（/api/info, /api/analyze）")
def t_studio():
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from .audio import wav_bytes
    from .audio.synth import demo_signal
    from .studio.server import _State, make_handler

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(_State(None, None)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        info = json.loads(urllib.request.urlopen(base + "/api/info", timeout=10).read())
        assert "version" in info
        html = urllib.request.urlopen(base + "/", timeout=10).read()
        assert b"Kotone Studio" in html
        y, truth = demo_signal()
        req = urllib.request.Request(base + "/api/analyze", data=wav_bytes(y, 16000), method="POST", headers={"Content-Type": "audio/wav"})
        d = json.loads(urllib.request.urlopen(req, timeout=30).read())
        assert len(d["segments"]) == len(truth) and d["waveform"] and d["prosody"]["f0"], d.get("error")
    finally:
        httpd.shutdown(); httpd.server_close()
    return "OK"


def run(verbose: bool = False) -> int:
    RESULTS.clear()
    for fn in [t_wav, t_resample, t_features, t_buffer, t_mic, t_vad, t_stream, t_f0, t_intonation, t_asr, t_onnx, t_api, t_studio]:
        fn()
    ok = 0
    for name, passed, msg in RESULTS:
        ok += passed
        line = msg if verbose or passed else msg
        print(f"[{'PASS' if passed else 'FAIL'}] {name} — {line.splitlines()[0] if passed and not verbose else line}")
    print(f"\n{ok}/{len(RESULTS)} passed")
    return 0 if ok == len(RESULTS) else 1
