"""Kotone CLI：  python -m kotone <command> ...   （インストール後は `kotone <command>`）"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_info(a) -> int:
    import numpy as np

    from . import __version__
    from .runtime import available_providers, models_dir, scan_models

    try:
        from .audio.mic import list_input_devices

        mics = len(list_input_devices())
    except Exception as e:
        mics = f"unavailable ({e.__class__.__name__})"
    models, model_errors = scan_models()
    _print({
        "kotone": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "onnxruntime_providers": available_providers(), "models_dir": str(models_dir()),
        "models": [{"name": m.name, "task": m.task, "has_weights": m.has_weights, "is_mock": m.is_mock} for m in models],
        "model_errors": model_errors,
        "input_devices": mics,
    })
    return 0


def cmd_models(a) -> int:
    from .runtime import scan_models

    ms, errors = scan_models()
    if not ms and not errors:
        print("登録済みモデルはありません（models/<name>/kotone_model.json）")
    for m in ms:
        print(f"{m.name:20s} task={m.task:4s} weights={'yes' if m.has_weights else 'NO '} mock={m.is_mock} {m.path}")
    for name, err in errors.items():
        print(f"{name:20s} 読み込みエラー: {err}")
    return 1 if errors else 0


def cmd_demo(a) -> int:
    from .audio import save_wav
    from .audio.synth import demo_signal

    y, truth = demo_signal()
    save_wav(a.out, y, 16000)
    _print({"out": str(a.out), "duration_s": round(y.size / 16000, 3), "truth_segments": truth, "note": "合成信号（人の声ではない）"})
    return 0


def cmd_convert(a) -> int:
    from .audio import load_audio, save_wav

    x, sr = load_audio(a.input)
    t = time.perf_counter()
    from .audio import resample

    y = resample(x, sr, a.sr)
    dt = time.perf_counter() - t
    save_wav(a.output, y, a.sr, "FLOAT" if a.float else "PCM_16")
    _print({"input_sr": sr, "output_sr": a.sr, "samples": int(y.size), "resample_s": round(dt, 4)})
    return 0


def cmd_features(a) -> int:
    import numpy as np

    from .audio import ensure_16k, log_mel

    f = log_mel(ensure_16k(a.input))
    if a.out:
        np.save(a.out, f)
    _print({"shape": list(f.shape), "mean": round(float(f.mean()), 3), "std": round(float(f.std()), 3), "saved": a.out})
    return 0


def cmd_vad(a) -> int:
    from .audio import ensure_16k
    from .vad import detect, get_backend

    y = ensure_16k(a.input)
    be = get_backend(a.model)
    t = time.perf_counter()
    segs = detect(y, 16000, model=be, threshold=a.threshold)
    dt = time.perf_counter() - t
    _print({"backend": be.name, "is_mock": be.is_mock, "segments": [s.to_list() for s in segs], "rtf": round(dt / (y.size / 16000), 4)})
    return 0


def cmd_asr(a) -> int:
    from .asr import transcribe

    _print(transcribe(a.input, model=a.model).to_dict())
    return 0


def cmd_prosody(a) -> int:
    from .prosody import analyze

    _print(analyze(a.input).to_dict(tracks=a.tracks))
    return 0


def cmd_analyze(a) -> int:
    from .api import Kotone

    r = Kotone(vad=a.vad, asr=a.asr).analyze(a.input)
    _print(r.to_dict(tracks=a.tracks))
    return 0


def cmd_devices(a) -> int:
    from .audio.mic import list_input_devices

    devs = list_input_devices()
    if not devs:
        print("入力デバイスが見つかりません")
    for d in devs:
        print(f"[{d['index']}] {d['name']} ch={d['channels']} sr={d['default_samplerate']}")
    return 0


def cmd_record(a) -> int:
    from .audio import save_wav
    from .audio.mic import record

    print(f"{a.seconds} 秒録音します…（録音データは外部に送信されません）", file=sys.stderr)
    y = record(a.seconds, device=a.device)
    save_wav(a.out, y, 16000)
    print(f"保存しました: {a.out}", file=sys.stderr)
    return 0


def cmd_listen(a) -> int:
    from .audio.mic import MicStream
    from .vad import StreamingVAD, get_backend

    sv = StreamingVAD(get_backend(a.vad), end_silence=a.end_silence)
    print("マイク入力の発話区間を表示します（Ctrl+C で終了）", file=sys.stderr)
    try:
        with MicStream(device=a.device) as mic:
            for c in mic.chunks():
                for ev, t in sv.feed(c):
                    print(f"{ev:5s} {t:8.2f}s", flush=True)
    except KeyboardInterrupt:
        pass
    return 0


def cmd_studio(a) -> int:
    from .studio.server import serve

    serve(a.host, a.port, vad=a.vad, asr=a.asr, open_browser=not a.no_browser)
    return 0


def cmd_selftest(a) -> int:
    from ._selftest import run

    return run(verbose=a.verbose)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kotone", description="Kotone — Be light. 日本語音声 AI ツールキット（0.1-alpha）")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        return s

    add("info", cmd_info, "環境・モデル・デバイス情報")
    add("models", cmd_models, "登録済みモデル一覧")
    s = add("demo", cmd_demo, "デモ用合成 WAV を作成")
    s.add_argument("out", nargs="?", default=".tmp/kotone_demo.wav")
    s = add("convert", cmd_convert, "WAV をモノラル・指定周波数に変換")
    s.add_argument("input"); s.add_argument("output"); s.add_argument("--sr", type=int, default=16000); s.add_argument("--float", action="store_true")
    s = add("features", cmd_features, "対数メル特徴量（16k/80mel/10ms）")
    s.add_argument("input"); s.add_argument("--out")
    s = add("vad", cmd_vad, "発話区間検出")
    s.add_argument("input"); s.add_argument("--model", default=None, help="energy（既定）またはモデル名/パス"); s.add_argument("--threshold", type=float, default=None, help="既定はモデルの指定値")
    s = add("asr", cmd_asr, "音素認識（モデル未指定時はモック）")
    s.add_argument("input"); s.add_argument("--model", default=None)
    s = add("prosody", cmd_prosody, "ピッチ・抑揚・発話速度")
    s.add_argument("input"); s.add_argument("--tracks", action="store_true")
    s = add("analyze", cmd_analyze, "VAD＋ASR＋韻律の一括解析")
    s.add_argument("input"); s.add_argument("--vad"); s.add_argument("--asr"); s.add_argument("--tracks", action="store_true")
    add("devices", cmd_devices, "マイク入力デバイス一覧")
    s = add("record", cmd_record, "マイクから録音して WAV 保存")
    s.add_argument("out"); s.add_argument("--seconds", type=float, default=5.0); s.add_argument("--device", default=None)
    s = add("listen", cmd_listen, "マイク入力のリアルタイム VAD")
    s.add_argument("--vad"); s.add_argument("--device", default=None); s.add_argument("--end-silence", type=float, default=0.5)
    s = add("studio", cmd_studio, "Kotone Studio（ローカル Web UI）を起動")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s.add_argument("--vad"); s.add_argument("--asr"); s.add_argument("--no-browser", action="store_true")
    s = add("selftest", cmd_selftest, "SE 部門の自己テスト")
    s.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    a = build_parser().parse_args(argv)
    try:
        return int(a.fn(a) or 0)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
