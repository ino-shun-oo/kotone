"""Kotone Audio — 音声入出力・変換・特徴抽出。"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .buffer import RingBuffer
from .features import DEFAULT as DEFAULT_FEATURES
from .features import FeatureConfig, frame_energy_db, log_mel
from .io import WavError, read_wav, wav_bytes, write_wav
from .resample import resample, to_mono

TARGET_SR = 16000

AudioInput = Union[str, Path, bytes, np.ndarray]


def load_audio(src: AudioInput, sr: int | None = None) -> tuple[np.ndarray, int]:
    """WAV（パス／バイト列）を float32 モノラルで読み込む。sr 指定時はリサンプルする。"""
    x, file_sr = read_wav(src, mono=True)
    if sr is not None and sr != file_sr:
        return resample(x, file_sr, sr), sr
    return x, file_sr


def ensure_16k(x: AudioInput, sr: int | None = None) -> np.ndarray:
    """パス・バイト列・配列のいずれでも、16kHz モノラル float32 に揃える。

    配列を渡す場合は sr を必ず指定する。
    """
    if not isinstance(x, (str, Path, bytes, bytearray, np.ndarray)):
        if hasattr(x, "read"):  # ファイルオブジェクト
            y, _ = load_audio(x.read(), TARGET_SR)
            return y
        try:
            x = np.asarray(x, dtype=np.float32)  # list・array.array など
        except Exception as e:
            raise TypeError(f"音声入力として扱えない型です: {type(x).__name__}") from e
    if isinstance(x, np.ndarray):
        if sr is None:
            raise ValueError("配列入力には sr の指定が必要です")
        return resample(to_mono(x), sr, TARGET_SR)
    y, _ = load_audio(bytes(x) if isinstance(x, bytearray) else x, TARGET_SR)
    return y


def save_wav(path: Union[str, Path], x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    write_wav(path, x, sr, subtype)


__all__ = [
    "TARGET_SR", "load_audio", "ensure_16k", "save_wav", "read_wav", "write_wav", "wav_bytes", "WavError",
    "resample", "to_mono", "log_mel", "frame_energy_db", "FeatureConfig", "DEFAULT_FEATURES", "RingBuffer",
]
