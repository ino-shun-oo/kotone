"""Kotone VAD — 発話区間検出。

バックエンド：
  EnergyVAD … 適応閾値によるエネルギー VAD。**独自モデルではない暫定ベースライン**（ML の小型 VAD 完成まで）
  OnnxVAD   … ML 部門の ONNX モデル（features [1,T,80] → prob [1,T]）
どちらも 10ms フレームごとの発話確率を返し、共通の後処理で区間に変換する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .audio import TARGET_SR, ensure_16k
from .audio.features import DEFAULT, frame_energy_db, log_mel

HOP_S = DEFAULT.hop_length / DEFAULT.sample_rate  # 0.01 s


class VADBackend(Protocol):
    name: str
    is_mock: bool

    def frame_probs(self, x16k: np.ndarray) -> np.ndarray:
        """10ms フレームごとの発話確率 (T,)。T = 1 + len(x)//160。"""


@dataclass
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_list(self) -> list[float]:
        return [round(self.start, 3), round(self.end, 3)]


class EnergyVAD:
    """暫定ベースライン：雑音床からの相対エネルギーで判定する（独自モデルではない）。

    一括処理では雑音床を下位パーセンタイルで推定する。ただしダイナミックレンジが狭い
    （無音区間を含まない）場合は、雑音床を max_floor_db 以下に制限し、全区間発話の音声も検出できるようにする。
    ストリーミングでは StreamingVAD が雑音床を逐次追跡して floor_db に渡す。
    """

    name = "energy-baseline"
    is_mock = True  # 独自モデルではないことを明示

    def __init__(self, margin_db: float = 12.0, floor_percentile: float = 10.0, abs_floor_db: float = -60.0,
                 max_floor_db: float = -50.0, width_db: float = 3.0):
        self.margin_db = margin_db
        self.floor_percentile = floor_percentile
        self.abs_floor_db = abs_floor_db
        self.max_floor_db = max_floor_db
        self.width_db = width_db

    def estimate_floor(self, e: np.ndarray) -> float:
        lo = float(np.percentile(e, self.floor_percentile))
        hi = float(np.percentile(e, 95))
        if hi - lo < self.margin_db:  # 無音らしい区間がない
            lo = min(lo, self.max_floor_db)
        return max(lo, self.abs_floor_db - self.margin_db)

    def probs_from_energy(self, e: np.ndarray, floor_db: float) -> np.ndarray:
        thr = max(floor_db + self.margin_db, self.abs_floor_db)
        return (1.0 / (1.0 + np.exp(-(e - thr) / self.width_db))).astype(np.float32)

    def frame_probs(self, x16k: np.ndarray, floor_db: float | None = None) -> np.ndarray:
        e = frame_energy_db(x16k)
        if e.size == 0:
            return e
        return self.probs_from_energy(e, self.estimate_floor(e) if floor_db is None else floor_db)


class OnnxVAD:
    def __init__(self, model: str, providers: list[str] | None = None):
        from .runtime import OnnxModel, find_model, missing_weights_error

        self.info = find_model(model, task="vad")
        if not self.info.has_weights:
            raise missing_weights_error(self.info)
        self.model = OnnxModel(self.info.path, providers)
        self.name = f"onnx:{self.info.name}"
        self.is_mock = self.info.is_mock
        self.threshold = float(self.info.raw.get("threshold", 0.5))
        self.postprocess = parse_postprocess(self.info.raw.get("postprocess"), self.info.name)

    def frame_probs(self, x16k: np.ndarray) -> np.ndarray:
        feats = log_mel(x16k, self.info.features)[None]
        (p,) = self.model.run({self.info.input: feats}, [self.info.output])
        p = np.asarray(p, dtype=np.float32).reshape(-1)
        t = feats.shape[1]
        if p.size != t:  # モデル側のダウンサンプリングに対応して 10ms 格子へ伸長
            p = np.interp(np.linspace(0, p.size - 1, t), np.arange(p.size), p).astype(np.float32)
        return p


# kotone_model.json の任意ブロック "postprocess"（暫定仕様）。ミリ秒で書き、probs_to_segments の秒単位引数へ写す。
_POSTPROCESS_KEYS = {"min_speech_ms": "min_speech", "min_silence_ms": "min_silence", "pad_ms": "pad"}


def parse_postprocess(block, name: str = "") -> dict[str, float]:
    """postprocess ブロックを検証し {min_speech, min_silence, pad}（秒）を返す。ないキーは既定値のまま（返さない）。"""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError(f"{name}: postprocess はオブジェクトで指定してください")
    unknown = set(block) - set(_POSTPROCESS_KEYS)
    if unknown:
        raise ValueError(f"{name}: postprocess の未知のキー {sorted(unknown)}（使えるのは {sorted(_POSTPROCESS_KEYS)}）")
    out = {}
    for k, v in block.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 10_000:
            raise ValueError(f"{name}: postprocess.{k} は 0〜10000 の数値（ミリ秒）で指定してください: {v!r}")
        out[_POSTPROCESS_KEYS[k]] = v / 1000.0
    return out


def segment_params(be) -> dict[str, float]:
    """バックエンドが指定する区間化パラメータ（threshold と postprocess）。呼び出し側の明示指定が優先する。"""
    return {"threshold": float(getattr(be, "threshold", 0.5)), **getattr(be, "postprocess", {})}


def probs_to_segments(p: np.ndarray, threshold: float = 0.5, min_speech: float = 0.15, min_silence: float = 0.2,
                      pad: float = 0.05, hop: float = HOP_S, total: float | None = None) -> list[Segment]:
    """フレーム確率を区間に変換する（ヒステリシス、短い無音の結合、短い発話の除去、前後パディング）。"""
    if p.size == 0:
        return []
    on, off = threshold, max(threshold - 0.15, 0.05)
    active, segs, start = False, [], 0
    for i, v in enumerate(p):
        if not active and v >= on:
            active, start = True, i
        elif active and v < off:
            active = False
            segs.append([start, i])
    if active:
        segs.append([start, p.size])
    merged: list[list[int]] = []
    gap = int(round(min_silence / hop))
    for s in segs:
        if merged and s[0] - merged[-1][1] < gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    total = total if total is not None else (p.size - 1) * hop
    out = []
    for s, e in merged:
        if (e - s) * hop < min_speech:
            continue
        out.append(Segment(max(0.0, s * hop - pad), min(total, e * hop + pad)))
    return out


class Segments(list):
    """detect() の戻り値。list[Segment] として扱えるうえ、バックエンド情報を持つ。"""

    def __init__(self, items=(), backend: str = "", is_mock: bool = False):
        super().__init__(items)
        self.backend = backend
        self.is_mock = is_mock


_default: VADBackend | None = None


def get_backend(model: str | VADBackend | None = None) -> VADBackend:
    """None / "energy" → EnergyVAD、それ以外の文字列 → OnnxVAD（モデル名またはパス）。"""
    global _default
    if model is None or model == "energy":
        if _default is None:
            _default = EnergyVAD()
        return _default
    if isinstance(model, str):
        return OnnxVAD(model)
    return model


def detect(x, sr: int | None = None, model: str | VADBackend | None = None, **kw) -> Segments:
    """音声（パス・バイト列・配列+sr）から発話区間を返す。結果の .is_mock が真なら暫定バックエンドの出力。"""
    y = ensure_16k(x, sr)
    be = get_backend(model)
    kw = {**segment_params(be), **{k: v for k, v in kw.items() if v is not None}}
    segs = probs_to_segments(be.frame_probs(y), total=y.size / TARGET_SR, **kw)
    return Segments(segs, backend=be.name, is_mock=be.is_mock)


class StreamingVAD:
    """チャンク逐次入力の VAD。発話開始・終了イベントを返す（発話終了検出の基礎）。

    直近 context 秒の履歴でフレーム確率を再計算し、未処理かつ窓が確定したフレームだけを判定する。
    """

    def __init__(self, backend: VADBackend | None = None, threshold: float | None = None, end_silence: float = 0.5, context: float = 1.0):
        self.be = backend or get_backend()
        self.threshold = segment_params(self.be)["threshold"] if threshold is None else threshold
        self.end_frames = max(1, int(round(end_silence / HOP_S)))
        self.hop = DEFAULT.hop_length
        self.ctx = int(context * TARGET_SR) // self.hop * self.hop
        self._hist = np.zeros(0, np.float32)
        self._hist_start = 0  # 履歴先頭の絶対サンプル位置（hop の倍数）
        self._next = 0  # 次に判定する絶対フレーム番号
        self._in_speech = False
        self._silence = 0
        self.in_speech_since: float | None = None
        self.floor_db: float | None = None  # EnergyVAD 用の雑音床（逐次追跡）
        self.floor_rise_db_per_s = 2.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, chunk: np.ndarray) -> list[tuple[str, float]]:
        """16kHz チャンクを入力し、[("start"|"end", 時刻[s])] を返す。"""
        self._hist = np.concatenate([self._hist, np.asarray(chunk, np.float32).reshape(-1)])
        excess = (self._hist.size - self.ctx) // self.hop * self.hop
        if excess > 0:
            self._hist = self._hist[excess:]
            self._hist_start += excess
        base = self._hist_start // self.hop
        last_frame = (self._hist.size - DEFAULT.win_length // 2) // self.hop
        if isinstance(self.be, EnergyVAD):
            e = frame_energy_db(self._hist)
            if self.floor_db is None:
                self.floor_db = self.be.estimate_floor(e)
            rise = self.floor_rise_db_per_s * HOP_S
            for j in range(max(self._next - base, 0), min(last_frame + 1, e.size)):
                # 下がるときは素早く追従し、上がるときはゆっくり上げる（発話中に閾値が発話を追い越さない）
                self.floor_db = float(e[j]) if e[j] < self.floor_db else self.floor_db + rise
            probs = self.be.probs_from_energy(e, self.floor_db)
        else:
            probs = self.be.frame_probs(self._hist)
        # 窓（25ms）が履歴内に収まっている最後のフレームまでを確定とする
        last = last_frame
        events: list[tuple[str, float]] = []
        for j in range(max(self._next - base, 0), min(last + 1, probs.size)):
            t = (base + j) * HOP_S
            if probs[j] >= self.threshold:
                self._silence = 0
                if not self._in_speech:
                    self._in_speech, self.in_speech_since = True, t
                    events.append(("start", round(t, 3)))
            elif self._in_speech:
                self._silence += 1
                if self._silence >= self.end_frames:
                    self._in_speech, self.in_speech_since = False, None
                    events.append(("end", round(t - (self._silence - 1) * HOP_S, 3)))
            self._next = base + j + 1
        return events

    def flush(self) -> list[tuple[str, float]]:
        """入力終了時に呼ぶ。発話中なら、最後に処理したフレームの時刻で "end" を返す。"""
        if not self._in_speech:
            return []
        self._in_speech, self.in_speech_since = False, None
        return [("end", round((self._next - self._silence) * HOP_S, 3))]
