"""Kotone — Be light.  日本語音声 AI ツールキット（0.1-alpha、実験段階）。"""

__version__ = "0.1.0a0"

from .api import AnalysisResult, Kotone  # noqa: E402

__all__ = ["Kotone", "AnalysisResult", "__version__"]
