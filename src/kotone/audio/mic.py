"""マイク入力（sounddevice を遅延 import。extra: kotone[mic]）。

デバイスの入力を 16kHz モノラル float32 に変換し、一定長のチャンクで返す。
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .buffer import RingBuffer
from .resample import StreamResampler, resample


def _sd():
    try:
        import sounddevice as sd  # type: ignore
    except Exception as e:  # pragma: no cover - 環境依存
        raise RuntimeError("マイク入力には sounddevice が必要です（pip install 'kotone[mic]'）") from e
    return sd


def list_input_devices() -> list[dict]:
    sd = _sd()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            out.append({"index": i, "name": d["name"], "channels": d["max_input_channels"], "default_samplerate": d["default_samplerate"]})
    return out


class MicStream:
    """with MicStream() as mic: for chunk in mic.chunks(): ... の形で使う。"""

    def __init__(self, sample_rate: int = 16000, chunk_ms: int = 100, device: int | str | None = None, buffer_seconds: float = 10.0):
        self.sample_rate = sample_rate
        self.chunk = int(sample_rate * chunk_ms / 1000)
        self.device = device
        self._ring = RingBuffer(int(sample_rate * buffer_seconds))
        self._stream = None
        self._dev_sr: int | None = None
        self._rs: StreamResampler | None = None

    def _callback(self, indata, frames, time, status):  # pragma: no cover - デバイス依存
        x = indata.mean(axis=1) if indata.ndim == 2 else indata
        if self._dev_sr != self.sample_rate:
            if self._rs is None:
                self._rs = StreamResampler(self._dev_sr, self.sample_rate)
            x = self._rs.push(x)
        self._ring.write(x)

    def start(self) -> "MicStream":
        sd = _sd()
        try:
            info = sd.query_devices(self.device, "input")
        except Exception as e:
            raise RuntimeError("マイク入力デバイスが見つかりません（`kotone devices` で確認してください）") from e
        self._dev_sr = int(info["default_samplerate"])
        self._stream = sd.InputStream(samplerate=self._dev_sr, channels=1, dtype="float32", device=self.device,
                                      blocksize=int(self._dev_sr * 0.05), callback=self._callback)
        self._stream.start()
        return self

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "MicStream":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def dropped(self) -> int:
        return self._ring.dropped

    def chunks(self, timeout: float = 5.0) -> Iterator[np.ndarray]:
        import time

        last = time.monotonic()
        while self._stream is not None:
            c = self._ring.read_exact(self.chunk)
            if c is None:
                if time.monotonic() - last > timeout:
                    raise TimeoutError("マイクから音声が届きません")
                time.sleep(0.01)
                continue
            last = time.monotonic()
            yield c


def record(seconds: float, sample_rate: int = 16000, device: int | str | None = None) -> np.ndarray:
    """指定秒数録音して 16kHz モノラル float32 を返す。"""
    out = []
    need = int(seconds * sample_rate)
    with MicStream(sample_rate=sample_rate, device=device) as mic:
        got = 0
        for c in mic.chunks():
            out.append(c)
            got += c.size
            if got >= need:
                break
    return np.concatenate(out)[:need] if out else np.zeros(0, np.float32)
