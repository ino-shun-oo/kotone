"""有理数比のポリフェーズ・リサンプラ（numpy のみ）。

Kaiser 窓付き sinc の低域通過フィルタを、L/M 比で多相分解して適用する。
44.1kHz→16kHz（L=160, M=441）なども直接変換できる。
"""

from __future__ import annotations

from functools import lru_cache
from math import gcd

import numpy as np

# 片側のゼロ交差数（品質と速度のトレードオフ）
DEFAULT_HALF_TAPS = 48
_KAISER_BETA = 8.0
# 遮断周波数（出力ナイキストに対する比）。遷移帯域がナイキストをまたがないよう 1 未満にする
# 実測（48k→16k）：8.5kHz で 40dB、10kHz で 87dB の減衰、6kHz まで平坦、7kHz で -1.2dB（QA-BUG-001 対応）
_CUTOFF_RATIO = 0.94


@lru_cache(maxsize=32)
def _polyphase_filter(up: int, down: int, half_taps: int) -> tuple[np.ndarray, int]:
    """多相フィルタ行列 (up, taps_per_phase) と、そのフィルタ遅延（入力サンプル単位）を返す。"""
    cutoff = _CUTOFF_RATIO / max(up, down)  # ナイキスト比
    taps_per_phase = 2 * half_taps
    n = taps_per_phase * up
    t = (np.arange(n) - (n - 1) / 2.0)
    h = cutoff * np.sinc(cutoff * t) * np.kaiser(n, _KAISER_BETA)
    h *= up / h.sum()  # ゼロ挿入による振幅低下を補正
    # 位相 p の係数は h[p + k*up]
    poly = h.reshape(taps_per_phase, up).T.copy()
    delay = (n - 1) / 2.0 / up
    return poly.astype(np.float64), delay


def resample(x: np.ndarray, sr_in: int, sr_out: int, half_taps: int = DEFAULT_HALF_TAPS) -> np.ndarray:
    """1次元信号 x を sr_in から sr_out へ変換する。戻り値は float32。"""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("resample は 1 次元（モノラル）信号のみ対応")
    if sr_in == sr_out or x.size == 0:
        return x.copy()
    g = gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out) // g, int(sr_in) // g
    poly, delay = _polyphase_filter(up, down, half_taps)
    taps = poly.shape[1]
    n_out = int(np.ceil(x.size * up / down))
    # 出力 n は、ゼロ挿入後の位置 n*down + 遅延補正 に対応
    shift = int(round(delay * up))
    pos = np.arange(n_out, dtype=np.int64) * down + shift
    base = pos // up
    phase = pos % up
    pad = taps
    xp = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(pad, np.float32)])
    out = np.empty(n_out, dtype=np.float32)
    k = np.arange(taps, dtype=np.int64)
    chunk = 65536
    for s in range(0, n_out, chunk):
        b = base[s : s + chunk]
        ph = phase[s : s + chunk]
        idx = (b[:, None] - k[None, :]) + pad
        seg = xp[idx].astype(np.float64)
        out[s : s + chunk] = np.einsum("ij,ij->i", seg, poly[ph])
    return out


class StreamResampler:
    """ブロック単位で入力しても、一括の resample() と同じ出力になる逐次リサンプラ。

    マイク入力のように、短いブロックが続けて届く場合に使う（ブロック境界の不連続を防ぐ）。
    """

    def __init__(self, sr_in: int, sr_out: int, half_taps: int = DEFAULT_HALF_TAPS):
        g = gcd(int(sr_in), int(sr_out))
        self.up, self.down = int(sr_out) // g, int(sr_in) // g
        self.identity = sr_in == sr_out
        self.poly, delay = _polyphase_filter(self.up, self.down, half_taps)
        self.taps = self.poly.shape[1]
        self.shift = int(round(delay * self.up))
        self._buf = np.zeros(0, np.float32)
        self._buf_start = 0  # _buf[0] の絶対入力位置
        self._n_in = 0
        self._n_out = 0

    def _base(self, n: np.ndarray) -> np.ndarray:
        return (n * self.down + self.shift) // self.up

    def _produce(self, n_end: int) -> np.ndarray:
        if n_end <= self._n_out:
            return np.zeros(0, np.float32)
        n = np.arange(self._n_out, n_end, dtype=np.int64)
        pos = n * self.down + self.shift
        base, phase = pos // self.up, pos % self.up
        k = np.arange(self.taps, dtype=np.int64)
        idx = base[:, None] - k[None, :]  # 絶対入力位置
        rel = idx - self._buf_start
        valid = (idx >= 0) & (idx < self._n_in) & (rel >= 0) & (rel < self._buf.size)
        seg = np.where(valid, self._buf[np.clip(rel, 0, max(self._buf.size - 1, 0))] if self._buf.size else 0.0, 0.0)
        y = np.einsum("ij,ij->i", seg.astype(np.float64), self.poly[phase]).astype(np.float32)
        self._n_out = n_end
        # 以降の出力に不要な古い入力を捨てる
        keep_from = int(self._base(np.array([self._n_out]))[0]) - self.taps + 1
        drop = max(0, min(keep_from - self._buf_start, self._buf.size))
        if drop:
            self._buf = self._buf[drop:]
            self._buf_start += drop
        return y

    def push(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if self.identity:
            return x.copy()
        self._buf = np.concatenate([self._buf, x])
        self._n_in += x.size
        # base(n) <= n_in - 1 を満たす出力まで確定できる
        n_end = ((self._n_in - 1) * self.up - self.shift) // self.down + 1 if self._n_in else 0
        return self._produce(max(n_end, self._n_out))

    def flush(self) -> np.ndarray:
        """入力終了時に残りを出力する（全体の出力長は ceil(n_in * up / down)）。"""
        if self.identity:
            return np.zeros(0, np.float32)
        return self._produce(int(np.ceil(self._n_in * self.up / self.down)))


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x
