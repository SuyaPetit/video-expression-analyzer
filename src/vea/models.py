"""Core Pydantic data models and emotion taxonomy for Video Expression Analyzer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class EmotionSpec(BaseModel):
    """Definition of a single tracked emotion class and its display color."""

    name: str
    color: str
    description: str = ""


DEFAULT_EMOTIONS: list[EmotionSpec] = [
    EmotionSpec(name="愤怒", color="#F25757", description="Angry, furious, shouting, furrowed brows"),
    EmotionSpec(name="急躁", color="#F79D45", description="Impatient, agitated, rushed, restless"),
    EmotionSpec(name="激动", color="#F8D056", description="Excited, hyped, energetic, wide-eyed"),
    EmotionSpec(name="疑惑", color="#8A8CF2", description="Confused, puzzled, tilted head, squinting"),
    EmotionSpec(name="戏谑", color="#B48CE8", description="Teasing, sarcastic, playful smirk"),
    EmotionSpec(name="苦笑", color="#E87BB5", description="Wry smile, awkward grin, embarrassed laugh"),
    EmotionSpec(name="专注", color="#4CC7AA", description="Focused, locked-in, steady gaze"),
    EmotionSpec(name="平静", color="#78D895", description="Calm, relaxed, neutral composure"),
    EmotionSpec(name="认真", color="#53BEE8", description="Earnest, serious, deliberate expression"),
    EmotionSpec(name="无奈", color="#8AC4F2", description="Helpless, resigned, sighing"),
]


def apportion_integers(weights: dict[str, float], target_sum: int = 100) -> dict[str, int]:
    """Convert non-negative weights into integers summing exactly to target_sum (Hamilton method)."""
    if not weights:
        return {}
    keys = list(weights.keys())
    clean = {k: max(0.0, float(weights[k])) for k in keys}
    total = sum(clean.values())
    if total <= 0.0:
        base = target_sum // len(keys)
        rem = target_sum - base * len(keys)
        return {k: base + (1 if idx < rem else 0) for idx, k in enumerate(keys)}

    scaled = {k: clean[k] * target_sum / total for k in keys}
    floors = {k: int(scaled[k]) for k in keys}
    remainder = target_sum - sum(floors.values())
    if remainder > 0:
        order = sorted(keys, key=lambda k: (scaled[k] - floors[k], clean[k]), reverse=True)
        for k in order[:remainder]:
            floors[k] += 1
    return floors


def normalize_emotions(
    raw: dict[str, float],
    emotions: list[EmotionSpec] | None = None,
) -> dict[str, float]:
    """Normalize emotion weights so all specified classes are present and sum to 100.0."""
    specs = emotions or DEFAULT_EMOTIONS
    names = [e.name for e in specs]
    if not names:
        return {}

    cleaned = {name: max(0.0, float(raw.get(name, 0.0))) for name in names}
    total = sum(cleaned.values())
    if total <= 0.0:
        # Uniform fallback if all zero/invalid
        even = round(100.0 / len(names), 2)
        out = {name: even for name in names}
    else:
        out = {name: round(cleaned[name] * 100.0 / total, 2) for name in names}

    # Adjust largest entry by residual so sum is exactly 100.0
    diff = round(100.0 - sum(out.values()), 2)
    if diff != 0.0:
        anchor = max(names, key=lambda n: out[n])
        out[anchor] = round(max(0.0, out[anchor] + diff), 2)
    return out


def compute_top4(
    normalized: dict[str, float],
    emotions: list[EmotionSpec] | None = None,
) -> list[dict[str, Any]]:
    """Return the top 4 emotions with integer scores renormalized to sum to 100."""
    specs = emotions or DEFAULT_EMOTIONS
    color_map = {e.name: e.color for e in specs}
    ranked = sorted(normalized.items(), key=lambda kv: kv[1], reverse=True)[:4]
    top_weights = {name: score for name, score in ranked}
    int_scores = apportion_integers(top_weights, target_sum=100)
    return [
        {
            "name": name,
            "color": color_map.get(name, "#8AC4F2"),
            "score": int_scores[name],
        }
        for name, _ in ranked
    ]


class FaceBox(BaseModel):
    """Normalized (0..1) face bounding box and circular reticle geometry."""

    x: float
    y: float
    w: float
    h: float
    cx: float
    cy: float
    radius: float
    confidence: float = 1.0


class EmotionFrame(BaseModel):
    """Single sampled timestamp frame with tracked face and 10-class emotion distribution."""

    time_sec: float
    frame_index: int
    face: FaceBox | None = None
    emotions: dict[str, float]
    dominant_emotion: str
    dominant_score: float
    top4: list[dict[str, Any]]
    note: str = ""


class TranscriptSegment(BaseModel):
    """Speech transcript segment aligned to video timestamps."""

    start: float
    end: float
    text: str


class AnalysisConfig(BaseModel):
    """Configuration for running video expression analysis."""

    source_path: str
    backend: Literal["local", "openai_compat", "anthropic", "gemini"] = "local"
    sample_fps: float = 2.0
    start_sec: float | None = None
    end_sec: float | None = None
    model: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    emotions: list[EmotionSpec] | None = None
    enable_asr: bool = False


class AnalysisResult(BaseModel):
    """Complete video analysis output saved to result.json."""

    job_id: str
    source_path: str
    duration_sec: float
    fps: float
    width: int
    height: int
    backend: str
    emotions: list[EmotionSpec]
    frames: list[EmotionFrame]
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RenderConfig(BaseModel):
    """Configuration for rendering the adaptive annotated MP4."""

    layout_mode: Literal[
        "auto",
        "landscape_bottom",
        "portrait_side",
        "portrait_bottom",
        "vertical_3panel",
    ] = "auto"
    width: int | None = None
    height: int | None = None
    fps: int = 24
    include_audio: bool = True
    output_path: str | None = None


def resolve_render_layout(
    config: RenderConfig,
    src_width: int,
    src_height: int,
) -> tuple[str, int, int]:
    """Resolve effective layout mode and output (width, height) from source dimensions."""
    mode = config.layout_mode
    if mode == "auto":
        mode = "landscape_bottom" if src_width >= src_height else "portrait_side"

    defaults = {
        "landscape_bottom": (1920, 1080),
        "portrait_side": (1920, 1080),
        "portrait_bottom": (1080, 1920),
        "vertical_3panel": (884, 1920),
    }
    def_w, def_h = defaults[mode]
    out_w = int(config.width) if config.width is not None else def_w
    out_h = int(config.height) if config.height is not None else def_h
    # Ensure even dimensions for H.264 yuv420p encoding
    out_w += out_w % 2
    out_h += out_h % 2
    return mode, out_w, out_h
