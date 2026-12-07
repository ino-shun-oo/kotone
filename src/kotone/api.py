"""Kotone SDK — 各モジュールを束ねる共通 API。

    from kotone import Kotone
    k = Kotone()                                  # 既定：エネルギー VAD（暫定）＋モック ASR
    k = Kotone(vad="vad_tiny", asr="phoneme_ctc") # ML の ONNX モデルへ差し替え（models/<name>/）
    r = k.analyze("sample.wav")
    print(r.to_dict())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import asr as _asr
from . import prosody as _prosody
from . import vad as _vad
from .audio import TARGET_SR, ensure_16k
from .runtime import Timer


@dataclass
class AnalysisResult:
    duration_s: float
    segments: list[_vad.Segment]
    vad_probs: np.ndarray
    transcript: _asr.ASRResult | None
    segment_transcripts: list[_asr.ASRResult]
    prosody: _prosody.ProsodyResult | None
    timings: dict[str, float] = field(default_factory=dict)
    backends: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, tracks: bool = False) -> dict:
        d = {
            "duration_s": round(self.duration_s, 3),
            "segments": [s.to_list() for s in self.segments],
            "transcript": self.transcript.to_dict() if self.transcript else None,
            "segment_transcripts": [t.to_dict() for t in self.segment_transcripts],
            "prosody": self.prosody.to_dict(tracks) if self.prosody else None,
            "timings": {k: round(v, 4) for k, v in self.timings.items()},
            "backends": self.backends,
        }
        if tracks:
            d["vad_probs"] = [round(float(v), 3) for v in self.vad_probs]
        return d


class Kotone:
    def __init__(self, vad: str | _vad.VADBackend | None = None, asr: str | _asr.ASRBackend | None = None):
        self.vad = _vad.get_backend(vad)
        self.asr = _asr.get_backend(asr)

    def detect(self, x, sr: int | None = None, **kw) -> list[_vad.Segment]:
        return _vad.detect(x, sr, model=self.vad, **kw)

    def transcribe(self, x, sr: int | None = None) -> _asr.ASRResult:
        return self.asr.transcribe(ensure_16k(x, sr))

    def prosody(self, x, sr: int | None = None) -> _prosody.ProsodyResult:
        return _prosody.analyze(x, sr)

    def analyze(self, x, sr: int | None = None, do_asr: bool = True, do_prosody: bool = True, per_segment: bool = True) -> AnalysisResult:
        y = ensure_16k(x, sr)
        dur = y.size / TARGET_SR
        timings: dict[str, float] = {}
        t = Timer(dur)
        probs = self.vad.frame_probs(y)
        segs = _vad.probs_to_segments(probs, total=dur, **_vad.segment_params(self.vad))
        timings["vad_s"] = t.stop().seconds
        tr, seg_tr = None, []
        if do_asr:
            t = Timer(dur)
            tr = self.asr.transcribe(y)
            if per_segment and not self.asr.is_mock:
                seg_tr = [self.asr.transcribe(y[int(s.start * TARGET_SR) : int(s.end * TARGET_SR)]) for s in segs]
            timings["asr_s"] = t.stop().seconds
        pr = None
        if do_prosody:
            t = Timer(dur)
            pr = _prosody.analyze(y, TARGET_SR)
            timings["prosody_s"] = t.stop().seconds
        total = sum(timings.values())
        timings["total_s"] = total
        timings["rtf"] = total / dur if dur > 0 else float("nan")
        backends = {"vad": self.vad.name, "vad_is_mock": self.vad.is_mock, "asr": self.asr.name, "asr_is_mock": self.asr.is_mock}
        return AnalysisResult(dur, segs, probs, tr, seg_tr, pr, timings, backends)
