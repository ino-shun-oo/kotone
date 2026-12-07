"""テスト・デモ用の合成音声（人の声ではない。公開・配布に問題のない信号）。

母音風の調波音（フォルマント付き）にピッチ曲線を与え、無音区間・雑音と組み合わせる。
実際の認識性能の評価には使えない（動作確認用）。
"""

from __future__ import annotations

import numpy as np

# 日本語 5 母音の第1・第2フォルマントの目安 [Hz]
FORMANTS = {"a": (800, 1200), "i": (300, 2300), "u": (350, 1300), "e": (500, 1900), "o": (500, 900)}


def vowel(duration: float, f0_start: float, f0_end: float, v: str = "a", sr: int = 16000, amp: float = 0.3) -> np.ndarray:
    n = int(duration * sr)
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    f1, f2 = FORMANTS[v]
    y = np.zeros(n)
    for k in range(1, int(sr / 2 / max(f0_start, f0_end))):
        fk = k * f0
        # フォルマント包絡による振幅
        g = np.exp(-(((fk - f1) / 150.0) ** 2)) + 0.6 * np.exp(-(((fk - f2) / 200.0) ** 2)) + 0.05
        y += g / k**0.5 * np.sin(k * phase)
    env = np.minimum(1.0, np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.02 * sr))
    y = y * env
    return (amp * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def demo_signal(sr: int = 16000, noise_db: float = -50.0, seed: int = 0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """無音・発話風区間を交互に含む約 4 秒の信号と、正解の発話区間 [(start, end)] を返す。"""
    rng = np.random.default_rng(seed)
    parts, truth, t = [], [], 0.0

    def silence(d):
        nonlocal t
        parts.append(np.zeros(int(d * sr), np.float32))
        t += d

    def speech(seq):
        nonlocal t
        start = t
        for v, d, a, b in seq:
            parts.append(vowel(d, a, b, v, sr))
            t += d
        truth.append((round(start, 3), round(t, 3)))

    silence(0.5)
    speech([("a", 0.25, 180, 200), ("i", 0.2, 200, 190), ("u", 0.25, 190, 160)])  # 下降調
    silence(0.6)
    speech([("o", 0.3, 150, 140), ("e", 0.25, 140, 150), ("a", 0.3, 150, 230)])  # 上昇調（疑問風）
    silence(0.5)
    speech([("e", 0.35, 120, 110)])
    silence(0.5)
    y = np.concatenate(parts)
    y = y + (10 ** (noise_db / 20)) * rng.standard_normal(y.size).astype(np.float32)
    return y.astype(np.float32), truth
