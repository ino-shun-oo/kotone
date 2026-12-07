"""Kotone Runtime — ローカル CPU 推論とモデル登録。

モデル配置規約（暫定仕様）：
  models/<name>/model.onnx         … 重み（配布していない。各自で用意）
  models/<name>/kotone_model.json  … マニフェスト
    {
      "task": "vad" | "asr",
      "input": "features",                 # 入力テンソル名  [1, T, 80] float32 log-mel
      "output": "prob" | "log_probs",      # VAD: [1, T]  / ASR: [1, T', V]（CTC, blank=0）
      "vocab": ["<blank>", ...],           # ASR のみ
      "features": {...},                   # 省略時は kotone.audio.features.DEFAULT
      "is_mock": false
    }
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.features import DEFAULT, FeatureConfig

MANIFEST = "kotone_model.json"
# features.py が実装している固定仕様（マニフェストに記述があれば値を照合する）
_FIXED_FEATURE_SPEC = {"mel": {"htk"}, "window": {"hann_periodic", "hann"}, "center": {True}}
_TASK_ALIASES = {"ctc": "asr", "phoneme_ctc": "asr"}


def project_root() -> Path:
    env = os.environ.get("KOTONE_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").is_file() and (p / "src" / "kotone").is_dir():
            return p
    return Path.cwd()


def models_dir() -> Path:
    return Path(os.environ.get("KOTONE_MODELS", project_root() / "models"))


@dataclass
class ModelInfo:
    name: str
    path: Path
    task: str
    input: str = "features"
    output: str = ""
    vocab: list[str] = field(default_factory=list)
    features: FeatureConfig = DEFAULT
    is_mock: bool = False
    has_weights: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, d: Path) -> "ModelInfo":
        m = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
        feats = DEFAULT
        if m.get("features"):
            f = dict(m["features"])
            # 実装が固定している仕様の記述キーは、値が一致すれば受け付ける
            for key, ok in _FIXED_FEATURE_SPEC.items():
                if key in f:
                    v = f.pop(key)
                    if v not in ok:
                        raise ValueError(f"features.{key}={v!r} は未対応です（対応: {sorted(map(str, ok))}）")
            known = set(FeatureConfig.__dataclass_fields__)
            unknown = set(f) - known
            if unknown:
                raise ValueError(f"features に未知のキーがあります: {sorted(unknown)}（使用可能: {sorted(known | set(_FIXED_FEATURE_SPEC))}）")
            feats = FeatureConfig(**f)
        task = _TASK_ALIASES.get(m["task"], m["task"])
        onnx = d / m.get("file", "model.onnx")
        return cls(name=d.name, path=onnx, task=task, input=m.get("input", "features"),
                   output=m.get("output", "prob" if task == "vad" else "log_probs"),
                   vocab=list(m.get("vocab", [])), features=feats, is_mock=bool(m.get("is_mock", False)),
                   has_weights=onnx.exists(), raw=m)


def scan_models(root: Path | None = None) -> tuple[list[ModelInfo], dict[str, str]]:
    """(読み込めたモデル, {ディレクトリ名: エラー内容}) を返す。"""
    root = root or models_dir()
    out, errors = [], {}
    if root.is_dir():
        for m in sorted(root.glob(f"*/{MANIFEST}")):
            try:
                out.append(ModelInfo.from_dir(m.parent))
            except Exception as e:
                errors[m.parent.name] = f"{e.__class__.__name__}: {e}"
    return out, errors


def list_models(root: Path | None = None) -> list[ModelInfo]:
    return scan_models(root)[0]


def missing_weights_error(info: "ModelInfo") -> FileNotFoundError:
    """重み（model.onnx）がないモデルを指定されたときの例外。重みは配布していないため、利用者の取る手段を示す。"""
    return FileNotFoundError(
        f"{info.path} がありません。モデルの重みは配布していません。"
        "kotone_model.json の契約に合う ONNX を用意して置くか、モデル指定を省略して暫定バックエンド（energy VAD・mock ASR）を使ってください"
    )


def find_model(name_or_path: str, task: str | None = None) -> ModelInfo:
    p = Path(name_or_path)
    if p.is_file() and p.suffix == ".onnx":
        return ModelInfo(name=p.stem, path=p, task=task or "", has_weights=True)
    d = p if (p / MANIFEST).exists() else models_dir() / name_or_path
    if not (d / MANIFEST).exists():
        raise FileNotFoundError(f"モデルが見つかりません: {name_or_path}（{MANIFEST} を探しました）")
    info = ModelInfo.from_dir(d)
    if task and info.task != task:
        raise ValueError(f"{info.name} は task={info.task} のモデルです（{task} が必要）")
    return info


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:
        return []
    return list(ort.get_available_providers())


class OnnxModel:
    """onnxruntime の薄いラッパ。CPU を必須とし、GPU プロバイダは指定時のみ使用する。"""

    def __init__(self, path: str | Path, providers: list[str] | None = None, threads: int | None = None):
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as e:
            raise RuntimeError("ONNX 推論には onnxruntime が必要です（pip install 'kotone[runtime]'）") from e
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=providers or ["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.last_ms = 0.0

    def run(self, feeds: dict[str, np.ndarray], outputs: list[str] | None = None) -> list[np.ndarray]:
        t = time.perf_counter()
        out = self.session.run(outputs, feeds)
        self.last_ms = (time.perf_counter() - t) * 1000
        return out


@dataclass
class Timer:
    """処理時間と RTF（処理時間 / 音声長）を測る。"""

    audio_seconds: float
    start: float = field(default_factory=time.perf_counter)
    seconds: float = 0.0

    def stop(self) -> "Timer":
        self.seconds = time.perf_counter() - self.start
        return self

    @property
    def rtf(self) -> float:
        return self.seconds / self.audio_seconds if self.audio_seconds > 0 else float("nan")


__all__ = ["ModelInfo", "OnnxModel", "Timer", "list_models", "scan_models", "find_model", "models_dir", "project_root", "available_providers", "MANIFEST"]
