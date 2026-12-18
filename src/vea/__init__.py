"""Video Expression Analyzer (vea)."""

from __future__ import annotations

__version__ = "0.1.0"

from vea.models import (
    DEFAULT_EMOTIONS,
    AnalysisConfig,
    AnalysisResult,
    EmotionFrame,
    EmotionSpec,
    FaceBox,
    RenderConfig,
    TranscriptSegment,
)

__all__ = [
    "__version__",
    "DEFAULT_EMOTIONS",
    "EmotionSpec",
    "FaceBox",
    "EmotionFrame",
    "TranscriptSegment",
    "AnalysisConfig",
    "AnalysisResult",
    "RenderConfig",
]
