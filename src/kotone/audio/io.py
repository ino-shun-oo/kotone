"""WAV 入出力（標準ライブラリ + numpy のみ）。

対応形式：RIFF/WAVE、PCM 8/16/24/32bit、IEEE float 32/64bit、WAVE_FORMAT_EXTENSIBLE。
読み込み結果は常に float32・[-1, 1]。チャンネルは平均してモノラル化できる。
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np

PathOrFile = Union[str, Path, BinaryIO, bytes]

_PCM = 1
_FLOAT = 3
_EXTENSIBLE = 0xFFFE


class WavError(ValueError):
    pass


def _open(src: PathOrFile) -> BinaryIO:
    if isinstance(src, (bytes, bytearray)):
        return io.BytesIO(src)
    if isinstance(src, (str, Path)):
        return open(src, "rb")
    return src


def read_wav(src: PathOrFile, mono: bool = True) -> tuple[np.ndarray, int]:
    """WAV を読み込む。戻り値は (float32 配列, サンプリング周波数)。

    mono=True なら shape (N,)、False なら (N, C)。
    """
    f = _open(src)
    close = isinstance(src, (str, Path))
    try:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise WavError("RIFF/WAVE ファイルではありません")
        fmt = None
        data = None
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            body = f.read(size)
            if size % 2:
                f.read(1)
            if cid == b"fmt ":
                fmt = body
            elif cid == b"data":
                data = body
                if fmt is not None:
                    break
        if fmt is None or data is None:
            raise WavError("fmt または data チャンクがありません")
        tag, channels, sr, _, block, bits = struct.unpack("<HHIIHH", fmt[:16])
        if tag == _EXTENSIBLE and len(fmt) >= 26:
            tag = struct.unpack("<H", fmt[24:26])[0]
        if channels < 1 or block < 1:
            raise WavError("不正なチャンネル数／ブロック長")
        n = len(data) // block
        data = data[: n * block]
        width = block // channels
        if tag == _PCM:
            if width == 1:
                x = (np.frombuffer(data, np.uint8).astype(np.float32) - 128.0) / 128.0
            elif width == 2:
                x = np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
            elif width == 3:
                b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
                v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                v = np.where(v & 0x800000, v - 0x1000000, v)
                x = v.astype(np.float32) / 8388608.0
            elif width == 4:
                x = (np.frombuffer(data, "<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
            else:
                raise WavError(f"未対応の PCM ビット幅: {bits}")
        elif tag == _FLOAT:
            if width == 4:
                x = np.frombuffer(data, "<f4").astype(np.float32)
            elif width == 8:
                x = np.frombuffer(data, "<f8").astype(np.float32)
            else:
                raise WavError(f"未対応の float ビット幅: {bits}")
        else:
            raise WavError(f"未対応の WAV 形式タグ: {tag:#x}（PCM / IEEE float のみ対応）")
        x = x.reshape(-1, channels)
        if mono:
            x = x.mean(axis=1) if channels > 1 else x[:, 0]
        return np.ascontiguousarray(x, dtype=np.float32), int(sr)
    finally:
        if close:
            f.close()


def write_wav(dst: Union[str, Path, BinaryIO], x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    """WAV を書き出す。subtype は PCM_16 / FLOAT。x は (N,) または (N, C)。"""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    channels = x.shape[1]
    if subtype == "PCM_16":
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
        tag, width = _PCM, 2
    elif subtype == "FLOAT":
        pcm = x.astype("<f4")
        tag, width = _FLOAT, 4
    else:
        raise ValueError(f"未対応の subtype: {subtype}")
    payload = pcm.tobytes()
    fmt = struct.pack("<HHIIHH", tag, channels, int(sr), int(sr) * channels * width, channels * width, width * 8)
    out = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(payload)) + b"WAVE"
    out += b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload)) + payload
    if isinstance(dst, (str, Path)):
        Path(dst).write_bytes(out)
    else:
        dst.write(out)


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    write_wav(buf, x, sr)
    return buf.getvalue()
