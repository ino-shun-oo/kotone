"""音響特徴量（numpy 参照実装）。

Kotone の暫定共通仕様（ML と共有）：
  16kHz, n_fft=512, win=400 (25ms, Hann), hop=160 (10ms), 80 mel (HTK, 0–8000Hz),
  log(max(mel_power, 1e-10))。フレーム t の中心は t*hop サンプル（両端は反射パディング）。
フレーム数は 1 + len(x)//hop。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    log_floor: float = 1e-10

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = FeatureConfig()


def frame_signal(x: np.ndarray, frame: int, hop: int, center: bool = True) -> np.ndarray:
    """(T, frame) のフレーム行列を返す（コピーなしのビュー）。"""
    x = np.asarray(x, dtype=np.float32)
    if center:
        pad = frame // 2
        mode = "reflect" if x.size > pad else "constant"
        x = np.pad(x, (pad, pad), mode=mode)
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    n = 1 + (x.size - frame) // hop
    return np.lib.stride_tricks.as_strided(x, shape=(n, frame), strides=(x.strides[0] * hop, x.strides[0]), writeable=False)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    """(n_mels, n_fft//2+1) の三角フィルタ（HTK mel、正規化なし）。"""
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz = _mel_to_hz(mels)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        dn = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    return fb


@lru_cache(maxsize=8)
def _window(win_length: int, n_fft: int) -> np.ndarray:
    w = np.hanning(win_length + 1)[:-1].astype(np.float32)  # periodic Hann
    left = (n_fft - win_length) // 2
    return np.pad(w, (left, n_fft - win_length - left))


def power_spectrogram(x: np.ndarray, cfg: FeatureConfig = DEFAULT) -> np.ndarray:
    frames = frame_signal(x, cfg.n_fft, cfg.hop_length, center=True)
    spec = np.fft.rfft(frames * _window(cfg.win_length, cfg.n_fft), axis=1)
    return (spec.real**2 + spec.imag**2).astype(np.float32)


def log_mel(x: np.ndarray, cfg: FeatureConfig = DEFAULT) -> np.ndarray:
    """(T, n_mels) の対数メルスペクトログラムを返す。x は cfg.sample_rate のモノラル float。"""
    p = power_spectrogram(x, cfg)
    fb = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max)
    return np.log(np.maximum(p @ fb.T, cfg.log_floor)).astype(np.float32)


def frame_energy_db(x: np.ndarray, frame: int = 400, hop: int = 160) -> np.ndarray:
    """フレームごとの RMS エネルギー [dBFS]。フレーム数は log_mel と一致する。"""
    f = frame_signal(x, frame, hop, center=True)
    rms = np.sqrt(np.mean(f.astype(np.float64) ** 2, axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)
