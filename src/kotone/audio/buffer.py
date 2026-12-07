"""ストリーミング用の音声リングバッファ。"""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    """float32 モノラルのスレッドセーフなリングバッファ。

    容量を超えて書き込んだ場合は最も古いサンプルを捨て、dropped に件数を加算する。
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity は正の整数")
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._start = 0
        self._size = 0
        self._lock = threading.Lock()
        self.dropped = 0
        self.total_written = 0

    @property
    def capacity(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return self._size

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        with self._lock:
            self.total_written += x.size
            if x.size >= self._cap:
                self.dropped += self._size + x.size - self._cap
                self._buf[:] = x[-self._cap :]
                self._start, self._size = 0, self._cap
                return
            overflow = max(0, self._size + x.size - self._cap)
            if overflow:
                self._start = (self._start + overflow) % self._cap
                self._size -= overflow
                self.dropped += overflow
            end = (self._start + self._size) % self._cap
            first = min(x.size, self._cap - end)
            self._buf[end : end + first] = x[:first]
            self._buf[: x.size - first] = x[first:]
            self._size += x.size

    def _copy(self, n: int) -> np.ndarray:
        idx = (self._start + np.arange(n)) % self._cap
        return self._buf[idx].copy()

    def peek(self, n: int | None = None) -> np.ndarray:
        with self._lock:
            n = self._size if n is None else min(n, self._size)
            return self._copy(n)

    def read(self, n: int | None = None) -> np.ndarray:
        """最大 n サンプルを取り出す（取り出した分はバッファから消える）。"""
        with self._lock:
            n = self._size if n is None else min(n, self._size)
            out = self._copy(n)
            self._start = (self._start + n) % self._cap
            self._size -= n
            return out

    def read_exact(self, n: int) -> np.ndarray | None:
        """n サンプルそろっていれば取り出し、足りなければ None。"""
        with self._lock:
            if self._size < n:
                return None
            out = self._copy(n)
            self._start = (self._start + n) % self._cap
            self._size -= n
            return out

    def clear(self) -> None:
        with self._lock:
            self._start = self._size = 0
