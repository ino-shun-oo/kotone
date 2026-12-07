"""Kotone Prosody — ピッチ・抑揚・発話速度の解析（信号処理のみ、学習なし）。

  f0      … YIN（累積平均正規化差分関数）。10ms ホップ、40ms 窓、60–500Hz
  energy  … フレーム RMS [dBFS]
  rate    … 有声区間のエネルギー包絡のピーク数 / 発話時間（拍数の**簡易推定**。検証前）
  intonation … 末尾 300ms の f0 傾き [半音/秒] から上昇調・下降調を判定（疑問イントネーションの手掛かり）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio import TARGET_SR, ensure_16k
from .audio.features import frame_energy_db, frame_signal

HOP = 160
WIN = 640  # 40ms


def yin_f0(x: np.ndarray, sr: int = TARGET_SR, fmin: float = 60.0, fmax: float = 500.0, threshold: float = 0.15,
           hop: int = HOP, win: int = WIN) -> tuple[np.ndarray, np.ndarray]:
    """(f0[Hz]（無声は 0）, 周期性 0..1) を返す。フレーム数は 1 + len(x)//hop。"""
    frames = frame_signal(x, win, hop, center=True).astype(np.float64)
    frames = frames - frames.mean(axis=1, keepdims=True)
    tau_min, tau_max = max(2, int(sr / fmax)), min(win // 2, int(sr / fmin))
    n = 1 << int(np.ceil(np.log2(2 * win)))
    w = win - tau_max
    # r(tau) = sum_{j<w} x_j x_{j+tau}（先頭 w サンプルと全体の相互相関）
    F = np.fft.rfft(frames, n=n, axis=1)
    H = np.fft.rfft(frames[:, :w], n=n, axis=1)
    acf = np.fft.irfft(F * np.conj(H), n=n, axis=1)[:, : tau_max + 1]
    sq = np.cumsum(frames**2, axis=1)
    # d(tau) = sum_{j<w} (x_j - x_{j+tau})^2 = e0 + e_tau - 2 r(tau)
    e0 = sq[:, w - 1][:, None]
    taus = np.arange(tau_max + 1)
    e_tau = sq[:, np.minimum(w - 1 + taus, win - 1)] - np.concatenate([np.zeros((frames.shape[0], 1)), sq[:, taus[1:] - 1]], axis=1)
    d = e0 + e_tau - 2 * acf
    d[:, 0] = 0
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * np.arange(1, tau_max + 1) / np.maximum(cum, 1e-12)
    f0 = np.zeros(frames.shape[0])
    per = np.zeros(frames.shape[0])
    seg = cmnd[:, tau_min : tau_max + 1]
    for i in range(seg.shape[0]):
        row = seg[i]
        below = np.nonzero(row < threshold)[0]
        if below.size == 0:
            continue
        j = below[0]
        while j + 1 < row.size and row[j + 1] < row[j]:
            j += 1
        # 放物線補間
        if 0 < j < row.size - 1:
            a, b, c = row[j - 1], row[j], row[j + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        else:
            off = 0.0
        tau = tau_min + j + off
        f0[i] = sr / tau
        per[i] = 1.0 - min(1.0, row[j])
    return f0.astype(np.float32), per.astype(np.float32)


@dataclass
class ProsodyResult:
    f0: np.ndarray
    energy_db: np.ndarray
    voiced: np.ndarray
    hop_s: float = HOP / TARGET_SR
    summary: dict = field(default_factory=dict)

    def to_dict(self, tracks: bool = False) -> dict:
        d = {"summary": self.summary}
        if tracks:
            d.update(hop_s=self.hop_s, f0=[round(float(v), 1) for v in self.f0], energy_db=[round(float(v), 1) for v in self.energy_db])
        return d


def _semitones(f: np.ndarray, ref: float) -> np.ndarray:
    return 12.0 * np.log2(f / ref)


def analyze(x, sr: int | None = None, energy_gate_db: float = 25.0) -> ProsodyResult:
    y = ensure_16k(x, sr)
    f0, per = yin_f0(y)
    e = frame_energy_db(y, frame=WIN, hop=HOP)
    n = min(f0.size, e.size)
    f0, per, e = f0[:n], per[:n], e[:n]
    # 静かすぎるフレームは無声扱い
    gate = (np.max(e) if e.size else 0.0) - energy_gate_db
    voiced = (f0 > 0) & (e > gate)
    f0 = np.where(voiced, f0, 0.0).astype(np.float32)
    hop_s = HOP / TARGET_SR
    s: dict = {"duration_s": round(y.size / TARGET_SR, 3), "voiced_ratio": round(float(voiced.mean()) if n else 0.0, 3)}
    vf = f0[voiced]
    if vf.size >= 3:
        med = float(np.median(vf))
        st = _semitones(vf, med)
        s.update(f0_median_hz=round(med, 1), f0_mean_hz=round(float(vf.mean()), 1),
                 f0_range_semitones=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2))
        idx = np.nonzero(voiced)[0]
        tail = idx[idx >= idx[-1] - int(0.3 / hop_s)]
        if tail.size >= 5:
            slope = np.polyfit(tail * hop_s, _semitones(f0[tail], med), 1)[0]
            s["final_slope_st_per_s"] = round(float(slope), 2)
            s["final_intonation"] = "rise" if slope > 6 else "fall" if slope < -6 else "flat"
    # 発話速度（簡易）：有声区間で平滑化エネルギーの極大を数える
    if voiced.sum() > 5:
        k = np.hanning(7)
        k /= k.sum()
        sm = np.convolve(np.where(voiced, e, gate), k, mode="same")
        peaks = np.nonzero((sm[1:-1] > sm[:-2]) & (sm[1:-1] >= sm[2:]) & voiced[1:-1] & (sm[1:-1] > gate + 6))[0]
        # 50ms 以内の近接ピークは 1 つとみなす
        kept = []
        for pk in peaks:
            if not kept or pk - kept[-1] > int(0.05 / hop_s):
                kept.append(pk)
        speech_s = float(voiced.sum()) * hop_s
        s["nuclei"] = len(kept)
        s["rate_nuclei_per_s"] = round(len(kept) / speech_s, 2) if speech_s > 0 else None
        s["rate_note"] = "簡易推定（モーラ数との対応は未検証）"
    return ProsodyResult(f0=f0, energy_db=e.astype(np.float32), voiced=voiced, hop_s=hop_s, summary=s)
