"""Kotone ASR — 日本語音素認識・音声認識（試作）。

バックエンド：
  MockASR … **モック**。認識はせず、発話区間の情報だけを返す（is_mock=True）。性能評価に使わないこと。
  OnnxASR … ML 部門の CTC 音素認識モデル（features [1,T,80] → log_probs [1,T',V], blank=0）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .audio import TARGET_SR, ensure_16k
from .audio.features import log_mel


@dataclass
class ASRResult:
    text: str
    phonemes: list[str] = field(default_factory=list)
    model: str = ""
    is_mock: bool = False
    confidence: float | None = None

    def to_dict(self) -> dict:
        return {"text": self.text, "phonemes": self.phonemes, "model": self.model, "is_mock": self.is_mock, "confidence": self.confidence}


class ASRBackend(Protocol):
    name: str
    is_mock: bool

    def transcribe(self, x16k: np.ndarray) -> ASRResult: ...


class MockASR:
    name = "mock"
    is_mock = True

    def transcribe(self, x16k: np.ndarray) -> ASRResult:
        from .vad import detect

        segs = detect(x16k, TARGET_SR)
        dur = sum(s.duration for s in segs)
        return ASRResult(text=f"[MOCK] 認識モデル未接続：発話区間 {len(segs)} 個（計 {dur:.2f} 秒）", phonemes=[], model=self.name, is_mock=True)


def ctc_greedy(log_probs: np.ndarray, vocab: list[str], blank: int = 0) -> tuple[list[str], float]:
    """CTC 貪欲復号。(T, V) → (トークン列, 平均最大確率)。"""
    lp = np.asarray(log_probs)
    if lp.ndim == 3:
        lp = lp[0]
    if lp.size == 0:
        return [], 0.0
    best = lp.argmax(axis=1)
    conf = float(np.exp(lp.max(axis=1)).mean())
    out, prev = [], -1
    for b in best:
        if b != prev and b != blank:
            out.append(vocab[b] if b < len(vocab) else f"<{b}>")
        prev = b
    return out, conf


# 音素列 → カタカナ変換（pyopenjtalk 形式の音素：DE マニフェストの phonemes と同じ体系）
# 無声化母音（A I U E O）は通常の母音として扱う。pau / sil は出力しない。
_VOWELS = "aiueo"
_CV_TABLE: dict[str, tuple[str, str, str, str, str]] = {
    "":   ("ア", "イ", "ウ", "エ", "オ"),
    "k":  ("カ", "キ", "ク", "ケ", "コ"), "g": ("ガ", "ギ", "グ", "ゲ", "ゴ"),
    "s":  ("サ", "スィ", "ス", "セ", "ソ"), "z": ("ザ", "ズィ", "ズ", "ゼ", "ゾ"),
    "sh": ("シャ", "シ", "シュ", "シェ", "ショ"), "j": ("ジャ", "ジ", "ジュ", "ジェ", "ジョ"),
    "t":  ("タ", "ティ", "トゥ", "テ", "ト"), "d": ("ダ", "ディ", "ドゥ", "デ", "ド"),
    "ch": ("チャ", "チ", "チュ", "チェ", "チョ"), "ts": ("ツァ", "ツィ", "ツ", "ツェ", "ツォ"),
    "n":  ("ナ", "ニ", "ヌ", "ネ", "ノ"), "h": ("ハ", "ヒ", "フ", "ヘ", "ホ"),
    "f":  ("ファ", "フィ", "フ", "フェ", "フォ"), "b": ("バ", "ビ", "ブ", "ベ", "ボ"),
    "p":  ("パ", "ピ", "プ", "ペ", "ポ"), "m": ("マ", "ミ", "ム", "メ", "モ"),
    "r":  ("ラ", "リ", "ル", "レ", "ロ"), "y": ("ヤ", "イ", "ユ", "イェ", "ヨ"),
    "w":  ("ワ", "ウィ", "ウ", "ウェ", "ヲ"), "v": ("ヴァ", "ヴィ", "ヴ", "ヴェ", "ヴォ"),
    "ky": ("キャ", "キ", "キュ", "キェ", "キョ"), "gy": ("ギャ", "ギ", "ギュ", "ギェ", "ギョ"),
    "ny": ("ニャ", "ニ", "ニュ", "ニェ", "ニョ"), "hy": ("ヒャ", "ヒ", "ヒュ", "ヒェ", "ヒョ"),
    "my": ("ミャ", "ミ", "ミュ", "ミェ", "ミョ"), "ry": ("リャ", "リ", "リュ", "リェ", "リョ"),
    "by": ("ビャ", "ビ", "ビュ", "ビェ", "ビョ"), "py": ("ピャ", "ピ", "ピュ", "ピェ", "ピョ"),
    "ty": ("テャ", "ティ", "テュ", "テェ", "テョ"), "dy": ("デャ", "ディ", "デュ", "デェ", "デョ"),
    "kw": ("クァ", "クィ", "ク", "クェ", "クォ"), "gw": ("グァ", "グィ", "グ", "グェ", "グォ"),
}
_SPECIAL = {"N": "ン", "cl": "ッ"}
_SKIP = {"pau", "sil", "<blank>", "<unk>", "sp"}


def phonemes_to_kana(ph: list[str]) -> str:
    """OpenJTalk 音素列をカタカナに変換する。未知の音素は無視する。"""
    out: list[str] = []
    i = 0
    seq = [p for p in ph if p not in _SKIP]
    while i < len(seq):
        p = seq[i]
        if p in _SPECIAL:
            out.append(_SPECIAL[p])
            i += 1
            continue
        if p.lower() in _VOWELS and len(p) == 1:
            out.append(_CV_TABLE[""][_VOWELS.index(p.lower())])
            i += 1
            continue
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        if p in _CV_TABLE and nxt is not None and len(nxt) == 1 and nxt.lower() in _VOWELS:
            out.append(_CV_TABLE[p][_VOWELS.index(nxt.lower())])
            i += 2
            continue
        # 母音が続かない子音（復号誤り等）は、ウ段で近似する
        if p in _CV_TABLE and p:
            out.append(_CV_TABLE[p][2])
        i += 1
    return "".join(out)


class OnnxASR:
    def __init__(self, model: str, providers: list[str] | None = None):
        from .runtime import OnnxModel, find_model, missing_weights_error

        self.info = find_model(model, task="asr")
        if not self.info.has_weights:
            raise missing_weights_error(self.info)
        if not self.info.vocab:
            raise ValueError(f"{self.info.name}: kotone_model.json に vocab がありません")
        self.model = OnnxModel(self.info.path, providers)
        self.name = f"onnx:{self.info.name}"
        self.is_mock = self.info.is_mock

    def transcribe(self, x16k: np.ndarray) -> ASRResult:
        feats = log_mel(x16k, self.info.features)[None]
        (lp,) = self.model.run({self.info.input: feats}, [self.info.output])
        ph, conf = ctc_greedy(lp, self.info.vocab, blank=int(self.info.raw.get("blank", 0)))
        return ASRResult(text=phonemes_to_kana(ph), phonemes=ph, model=self.name, is_mock=self.is_mock, confidence=conf)


_default: ASRBackend | None = None


def get_backend(model: str | ASRBackend | None = None) -> ASRBackend:
    global _default
    if model is None or model == "mock":
        if _default is None:
            _default = MockASR()
        return _default
    if isinstance(model, str):
        return OnnxASR(model)
    return model


def transcribe(x, sr: int | None = None, model: str | ASRBackend | None = None) -> ASRResult:
    return get_backend(model).transcribe(ensure_16k(x, sr))
