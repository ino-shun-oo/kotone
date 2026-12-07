"""データマニフェスト読み込み（DE 部門の仕様 datasets/MANIFEST_SPEC.md v0.1 に準拠）。

1 行 1 発話の JSONL。主なフィールド：
  id, dataset, split, audio（リポジトリルート相対の POSIX パス、16kHz モノラル 16bit WAV）,
  sr, num_samples, duration, speaker, text, phonemes（空白区切り OpenJTalk 音素、pau はポーズ）,
  kana, accent, vad [[s, e]]
DE の参照ローダー（datasets/kdata/loader.py）に依存しない、SDK 側の軽量リーダー。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .runtime import project_root


@dataclass
class Utterance:
    id: str
    audio: Path
    text: str = ""
    phonemes: list[str] = field(default_factory=list)
    vad: list[list[float]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def load(self) -> np.ndarray:
        from .audio import ensure_16k

        return ensure_16k(self.audio)


def read_manifest(path: str | Path, root: str | Path | None = None) -> Iterator[Utterance]:
    root = Path(root) if root else project_root()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ph = r.get("phonemes") or ""
            yield Utterance(id=str(r.get("id", "")), audio=root / r["audio"], text=r.get("text", ""),
                            phonemes=ph.split() if isinstance(ph, str) else list(ph), vad=r.get("vad") or [], raw=r)
