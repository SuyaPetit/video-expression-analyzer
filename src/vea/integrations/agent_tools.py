"""Universal LLM Agent tool schemas, dispatcher, and adapters for Video Expression Analyzer."""

from __future__ import annotations

import base64
import copy
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from vea.models import (
    AnalysisConfig,
    EmotionSpec,
    RenderConfig,
    resolve_render_layout,
)
from vea.storage import (
    create_job_id,
    get_job_dir,
    list_jobs as storage_list_jobs,
    load_job_status,
    load_result,
    save_job_status,
    save_result,
)

# ---------------------------------------------------------------------------
# Pydantic tool argument models (8 canonical tools)
# ---------------------------------------------------------------------------


class AnalyzeVideoInput(BaseModel):
    """Input schema for analyze_video."""

    source_path: str = Field(
        ...,
        description="Absolute or relative path to the local video file (MP4/MOV/MKV/AVI/WebM).",
    )
    backend: Literal["local", "openai_compat", "anthropic", "gemini"] = Field(
        default="local",
        description=(
            "Emotion analysis backend: 'local' (CPU zero-API-key heuristic), "
            "'openai_compat' (GPT/Qwen-VL/Ollama/vLLM), 'anthropic' (Claude), or 'gemini'."
        ),
    )
    sample_fps: float = Field(
        default=2.0,
        gt=0.0,
        le=30.0,
        description="Frame sampling rate in frames per second (recommended 1.0 to 4.0).",
    )
    start_sec: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional start timestamp in seconds to trim analysis.",
    )
    end_sec: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional end timestamp in seconds to trim analysis.",
    )
    model: str | None = Field(
        default=None,
        description="VLM model name when using openai_compat, anthropic, or gemini backend.",
    )
    api_base: str | None = Field(
        default=None,
        description="Custom OpenAI-compatible base URL (e.g. Qwen/DashScope or Ollama http://localhost:11434/v1).",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional API key overriding environment variables.",
    )
    enable_asr: bool = Field(
        default=False,
        description="Whether to transcribe speech audio alongside visual facial expression analysis.",
    )
    emotions: list[EmotionSpec] | None = Field(
        default=None,
        description="Optional custom list of EmotionSpec objects; defaults to the 10 standard Chinese emotions.",
    )
    run_async: bool = Field(
        default=False,
        description="If true, queue analysis in a background thread and return immediately with job_id.",
    )


class GetJobStatusInput(BaseModel):
    """Input schema for get_job_status."""

    job_id: str = Field(..., description="Unique job identifier returned by analyze_video.")
    include_summary: bool = Field(
        default=True,
        description="Include emotion summary metadata when the job is completed.",
    )


class ListJobsInput(BaseModel):
    """Input schema for list_jobs."""

    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of recent jobs to return.",
    )


class GetEmotionTimelineInput(BaseModel):
    """Input schema for get_emotion_timeline."""

    job_id: str = Field(..., description="Completed analysis job identifier.")
    start_sec: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional timeline window start in seconds.",
    )
    end_sec: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional timeline window end in seconds.",
    )
    max_points: int = Field(
        default=120,
        ge=1,
        le=1000,
        description="Maximum number of timeline points returned (uniformly downsampled if exceeded).",
    )


class QueryEmotionPeaksInput(BaseModel):
    """Input schema for query_emotion_peaks."""

    job_id: str = Field(..., description="Completed analysis job identifier.")
    emotion: str | None = Field(
        default=None,
        description=(
            "Target emotion name (e.g. '愤怒', '激动', '苦笑', '专注'). "
            "Omit to query overall strongest peak moments across all emotions."
        ),
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of top peak moments to return.",
    )


class ExtractExpressionFrameInput(BaseModel):
    """Input schema for extract_expression_frame."""

    job_id: str = Field(..., description="Completed analysis job identifier.")
    time_sec: float = Field(
        ...,
        ge=0.0,
        description="Timestamp in seconds of the frame to extract.",
    )
    annotated: bool = Field(
        default=True,
        description="If true, draw the gold face reticle and dominant emotion badge on the extracted frame.",
    )
    include_base64: bool = Field(
        default=False,
        description="If true, include base64-encoded PNG data in addition to the saved file path.",
    )


class RenderAnnotatedVideoInput(BaseModel):
    """Input schema for render_annotated_video."""

    job_id: str = Field(..., description="Completed analysis job identifier.")
    layout_mode: Literal[
        "auto",
        "landscape_bottom",
        "portrait_side",
        "portrait_bottom",
        "vertical_3panel",
    ] = Field(
        default="auto",
        description=(
            "Output video layout: 'auto' adapts by source orientation (landscape->landscape_bottom, "
            "portrait->portrait_side), or choose 'landscape_bottom', 'portrait_side', "
            "'portrait_bottom', or 'vertical_3panel' (884x1920)."
        ),
    )
    width: int | None = Field(
        default=None,
        ge=320,
        le=3840,
        description="Optional output video width in pixels (auto-resolved from layout_mode if omitted).",
    )
    height: int | None = Field(
        default=None,
        ge=320,
        le=3840,
        description="Optional output video height in pixels (auto-resolved from layout_mode if omitted).",
    )
    fps: int = Field(
        default=24,
        ge=1,
        le=60,
        description="Output MP4 frame rate.",
    )
    include_audio: bool = Field(
        default=True,
        description="Mux original audio track into the rendered MP4.",
    )
    output_path: str | None = Field(
        default=None,
        description="Optional explicit destination MP4 file path; defaults to the job directory.",
    )


class SummarizeVideoEmotionsInput(BaseModel):
    """Input schema for summarize_video_emotions."""

    job_id: str = Field(..., description="Completed analysis job identifier.")


# ---------------------------------------------------------------------------
# Tool registry & execution handlers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolDefinition:
    """Canonical specification for a Video Expression Analyzer tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]


def _require_result(job_id: str):
    result = load_result(job_id)
    if result is None:
        status = load_job_status(job_id)
        if status is None:
            raise FileNotFoundError(f"Job not found: {job_id}")
        raise ValueError(
            f"Job {job_id} has no analysis result yet (status={status.get('status')})."
        )
    return result


def _downsample_frames(frames: list[Any], max_points: int) -> list[Any]:
    if len(frames) <= max_points:
        return frames
    if max_points == 1:
        return [frames[0]]
    step = (len(frames) - 1) / float(max_points - 1)
    indices = [round(i * step) for i in range(max_points)]
    return [frames[idx] for idx in indices]


def _execute_analyze_video(args: AnalyzeVideoInput) -> dict[str, Any]:
    from vea.engine.pipeline import analyze_video

    src = Path(args.source_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {args.source_path}")

    job_id = create_job_id()
    config = AnalysisConfig(
        source_path=str(src.resolve()),
        backend=args.backend,
        sample_fps=args.sample_fps,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        model=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        emotions=args.emotions,
        enable_asr=args.enable_asr,
    )

    if args.run_async:
        save_job_status(
            job_id=job_id,
            status="queued",
            progress=0.0,
            stage="queued",
            message="Analysis queued",
            source_path=config.source_path,
        )

        def _bg() -> None:
            try:
                save_job_status(
                    job_id=job_id,
                    status="running",
                    progress=0.05,
                    stage="initializing",
                    message="Starting video analysis",
                    source_path=config.source_path,
                )

                def _cb(progress: float, stage: str, message: str) -> None:
                    save_job_status(
                        job_id=job_id,
                        status="running",
                        progress=progress,
                        stage=stage,
                        message=message,
                    )

                result = analyze_video(config, progress_cb=_cb, job_id=job_id)
                save_result(result)
                save_job_status(
                    job_id=job_id,
                    status="completed",
                    progress=1.0,
                    stage="completed",
                    message="Analysis completed",
                    source_path=result.source_path,
                )
            except Exception as exc:  # pragma: no cover - background error guard
                save_job_status(
                    job_id=job_id,
                    status="failed",
                    progress=1.0,
                    stage="failed",
                    message=str(exc),
                )

        threading.Thread(target=_bg, daemon=True, name=f"vea-analyze-{job_id}").start()
        return {
            "job_id": job_id,
            "status": "queued",
            "source_path": config.source_path,
            "backend": config.backend,
        }

    save_job_status(
        job_id=job_id,
        status="running",
        progress=0.05,
        stage="initializing",
        message="Starting video analysis",
        source_path=config.source_path,
    )

    def _cb(progress: float, stage: str, message: str) -> None:
        save_job_status(
            job_id=job_id,
            status="running",
            progress=progress,
            stage=stage,
            message=message,
        )

    try:
        result = analyze_video(config, progress_cb=_cb, job_id=job_id)
        save_result(result)
        save_job_status(
            job_id=job_id,
            status="completed",
            progress=1.0,
            stage="completed",
            message="Analysis completed",
            source_path=result.source_path,
        )
    except Exception as exc:
        save_job_status(
            job_id=job_id,
            status="failed",
            progress=1.0,
            stage="failed",
            message=str(exc),
        )
        raise

    return {
        "job_id": result.job_id,
        "status": "completed",
        "source_path": result.source_path,
        "duration_sec": result.duration_sec,
        "fps": result.fps,
        "width": result.width,
        "height": result.height,
        "backend": result.backend,
        "frame_count": len(result.frames),
        "transcript_count": len(result.transcript),
        "summary": result.summary,
    }


def _execute_get_job_status(args: GetJobStatusInput) -> dict[str, Any]:
    status = load_job_status(args.job_id)
    result = load_result(args.job_id)
    if status is None and result is None:
        raise FileNotFoundError(f"Job not found: {args.job_id}")

    payload: dict[str, Any] = dict(status or {"job_id": args.job_id, "status": "completed"})
    if result is not None:
        payload.setdefault("source_path", result.source_path)
        payload["duration_sec"] = result.duration_sec
        payload["width"] = result.width
        payload["height"] = result.height
        payload["backend"] = result.backend
        payload["frame_count"] = len(result.frames)
        if args.include_summary:
            payload["summary"] = result.summary
    return payload


def _execute_list_jobs(args: ListJobsInput) -> dict[str, Any]:
    jobs = storage_list_jobs(limit=args.limit)
    return {"jobs": jobs, "count": len(jobs)}


def _execute_get_emotion_timeline(args: GetEmotionTimelineInput) -> dict[str, Any]:
    result = _require_result(args.job_id)
    frames = result.frames
    if args.start_sec is not None:
        frames = [f for f in frames if f.time_sec >= args.start_sec]
    if args.end_sec is not None:
        frames = [f for f in frames if f.time_sec <= args.end_sec]

    sampled = _downsample_frames(frames, args.max_points)
    return {
        "job_id": result.job_id,
        "duration_sec": result.duration_sec,
        "emotions": [e.model_dump() for e in result.emotions],
        "total_frames": len(frames),
        "returned_frames": len(sampled),
        "frames": [f.model_dump() for f in sampled],
    }


def _execute_query_emotion_peaks(args: QueryEmotionPeaksInput) -> dict[str, Any]:
    from vea.engine.pipeline import query_emotion_peaks

    result = _require_result(args.job_id)
    peaks = query_emotion_peaks(result, emotion=args.emotion, top_k=args.top_k)
    return {
        "job_id": result.job_id,
        "emotion": args.emotion,
        "top_k": args.top_k,
        "peaks": peaks,
    }


def _execute_extract_expression_frame(args: ExtractExpressionFrameInput) -> dict[str, Any]:
    from vea.engine.pipeline import extract_expression_frame

    result = _require_result(args.job_id)
    png_bytes = extract_expression_frame(
        result, time_sec=args.time_sec, annotated=args.annotated
    )

    frames_dir = get_job_dir(result.job_id) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    suffix = "ann" if args.annotated else "raw"
    out_file = frames_dir / f"frame_{args.time_sec:.2f}_{suffix}.png"
    out_file.write_bytes(png_bytes)

    closest = (
        min(result.frames, key=lambda f: abs(f.time_sec - args.time_sec))
        if result.frames
        else None
    )

    payload: dict[str, Any] = {
        "job_id": result.job_id,
        "time_sec": args.time_sec,
        "annotated": args.annotated,
        "saved_path": str(out_file),
        "mime_type": "image/png",
        "byte_size": len(png_bytes),
    }
    if closest is not None:
        payload["matched_frame_time"] = closest.time_sec
        payload["dominant_emotion"] = closest.dominant_emotion
        payload["dominant_score"] = closest.dominant_score
        payload["top4"] = closest.top4
        payload["note"] = closest.note
    if args.include_base64:
        payload["image_base64"] = base64.b64encode(png_bytes).decode("ascii")
    return payload


def _execute_render_annotated_video(args: RenderAnnotatedVideoInput) -> dict[str, Any]:
    from vea.engine.renderer import render_annotated_video

    result = _require_result(args.job_id)
    render_cfg = RenderConfig(
        layout_mode=args.layout_mode,
        width=args.width,
        height=args.height,
        fps=args.fps,
        include_audio=args.include_audio,
        output_path=args.output_path,
    )
    eff_mode, out_w, out_h = resolve_render_layout(
        render_cfg, result.width, result.height
    )
    output_path = render_annotated_video(result, render_config=render_cfg)
    existing = load_job_status(result.job_id) or {}
    save_job_status(
        job_id=result.job_id,
        status=existing.get("status", "completed"),
        progress=existing.get("progress", 1.0),
        stage=existing.get("stage", "completed"),
        message=f"Rendered {eff_mode} video ({out_w}x{out_h})",
        output_video_path=output_path,
    )
    return {
        "job_id": result.job_id,
        "layout_mode": eff_mode,
        "width": out_w,
        "height": out_h,
        "fps": args.fps,
        "output_path": output_path,
        "download_url": f"/api/v1/jobs/{result.job_id}/rendered-video",
    }


def _execute_summarize_video_emotions(args: SummarizeVideoEmotionsInput) -> dict[str, Any]:
    from vea.engine.pipeline import summarize_video_emotions

    result = _require_result(args.job_id)
    summary = summarize_video_emotions(result)
    return {
        "job_id": result.job_id,
        "source_path": result.source_path,
        "duration_sec": result.duration_sec,
        "backend": result.backend,
        "transcript_count": len(result.transcript),
        "summary": summary,
    }


TOOL_DEFINITIONS: list[ToolDefinition] = [
    ToolDefinition(
        name="analyze_video",
        description=(
            "Analyze a local video file to track the speaker's face/webcam ROI and compute "
            "a 10-class normalized emotion timeline (愤怒/急躁/激动/疑惑/戏谑/苦笑/专注/平静/认真/无奈) "
            "plus optional speech transcript. Returns job_id and summary."
        ),
        input_model=AnalyzeVideoInput,
        handler=_execute_analyze_video,
    ),
    ToolDefinition(
        name="get_job_status",
        description=(
            "Check progress, status, output paths, and summary of a Video Expression Analyzer job."
        ),
        input_model=GetJobStatusInput,
        handler=_execute_get_job_status,
    ),
    ToolDefinition(
        name="list_jobs",
        description="List recent video emotion analysis jobs ordered newest first.",
        input_model=ListJobsInput,
        handler=_execute_list_jobs,
    ),
    ToolDefinition(
        name="get_emotion_timeline",
        description=(
            "Retrieve the timestamped 10-emotion probability timeline for an analyzed video, "
            "optionally filtered to a [start_sec, end_sec] window and downsampled."
        ),
        input_model=GetEmotionTimelineInput,
        handler=_execute_get_emotion_timeline,
    ),
    ToolDefinition(
        name="query_emotion_peaks",
        description=(
            "Find top-K peak moments for a specific emotion (e.g. '愤怒', '激动', '苦笑') "
            "or overall dominant emotion intensity in an analyzed video."
        ),
        input_model=QueryEmotionPeaksInput,
        handler=_execute_query_emotion_peaks,
    ),
    ToolDefinition(
        name="extract_expression_frame",
        description=(
            "Extract a PNG keyframe at a given timestamp from an analyzed video, optionally "
            "annotated with the gold face reticle and dominant emotion badge."
        ),
        input_model=ExtractExpressionFrameInput,
        handler=_execute_extract_expression_frame,
    ),
    ToolDefinition(
        name="render_annotated_video",
        description=(
            "Render an annotated MP4 visualization with adaptive landscape/portrait layout "
            "(or explicit vertical_3panel 884x1920), gold face-tracking reticle, Top-4 ticker, "
            "and dynamically growing 100% stacked emotion chart."
        ),
        input_model=RenderAnnotatedVideoInput,
        handler=_execute_render_annotated_video,
    ),
    ToolDefinition(
        name="summarize_video_emotions",
        description=(
            "Get an aggregated emotion breakdown, dominant moods, emotional shift statistics, "
            "and key highlights for an analyzed video."
        ),
        input_model=SummarizeVideoEmotionsInput,
        handler=_execute_summarize_video_emotions,
    ),
]

TOOL_MAP: dict[str, ToolDefinition] = {t.name: t for t in TOOL_DEFINITIONS}


# ---------------------------------------------------------------------------
# JSON Schema normalization & universal provider exporters
# ---------------------------------------------------------------------------


def _resolve_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_resolve_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref = node["$ref"]
        ref_name = ref.split("/")[-1]
        if ref_name in defs:
            resolved = copy.deepcopy(defs[ref_name])
            for k, v in node.items():
                if k != "$ref":
                    resolved[k] = v
            return _resolve_refs(resolved, defs)
    return {
        k: _resolve_refs(v, defs)
        for k, v in node.items()
        if k not in ("$defs", "title")
    }


def _build_parameters_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {})
    cleaned = _resolve_refs(raw, defs)
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    return cleaned


def _sanitize_gemini_schema(node: Any) -> Any:
    """Convert Pydantic JSON Schema into Gemini-compatible function parameter schema."""
    if isinstance(node, list):
        return [_sanitize_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    if "anyOf" in node:
        non_null = [
            opt for opt in node["anyOf"] if not (isinstance(opt, dict) and opt.get("type") == "null")
        ]
        chosen = copy.deepcopy(non_null[0]) if non_null else {"type": "string"}
        for k, v in node.items():
            if k != "anyOf" and k not in chosen:
                chosen[k] = v
        node = chosen

    for k, v in node.items():
        if k in ("additionalProperties", "$schema", "$defs", "title", "default"):
            continue
        out[k] = _sanitize_gemini_schema(v)

    if "type" in out and isinstance(out["type"], str):
        out["type"] = out["type"].upper()
    return out


def get_openai_tools() -> list[dict[str, Any]]:
    """Return OpenAI / Qwen / DeepSeek / Ollama compatible function-calling tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": _build_parameters_schema(tool.input_model),
            },
        }
        for tool in TOOL_DEFINITIONS
    ]


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Return Anthropic Claude Messages API compatible tool definitions."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": _build_parameters_schema(tool.input_model),
        }
        for tool in TOOL_DEFINITIONS
    ]


def get_gemini_tools() -> list[dict[str, Any]]:
    """Return Google Gemini function_declarations tool payload."""
    declarations = [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": _sanitize_gemini_schema(
                _build_parameters_schema(tool.input_model)
            ),
        }
        for tool in TOOL_DEFINITIONS
    ]
    return [{"function_declarations": declarations}]


def get_openapi_tool_schema(server_url: str = "http://127.0.0.1:8000") -> dict[str, Any]:
    """Return an OpenAPI 3.1.0 specification describing all VEA agent tools."""
    schemas: dict[str, Any] = {}
    paths: dict[str, Any] = {
        "/api/v1/agent/call": {
            "post": {
                "operationId": "call_vea_tool",
                "summary": "Invoke any Video Expression Analyzer tool by name",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {
                                        "type": "string",
                                        "enum": [t.name for t in TOOL_DEFINITIONS],
                                    },
                                    "arguments": {
                                        "type": "object",
                                        "additionalProperties": True,
                                    },
                                },
                            }
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": "Tool execution JSON result",
                        "content": {
                            "application/json": {
                                "schema": {"type": "object", "additionalProperties": True}
                            }
                        },
                    }
                },
            }
        }
    }

    for tool in TOOL_DEFINITIONS:
        schema_name = f"{tool.name}_Input"
        schemas[schema_name] = _build_parameters_schema(tool.input_model)
        paths[f"/api/v1/agent/tools/{tool.name}"] = {
            "post": {
                "operationId": tool.name,
                "summary": tool.description,
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": f"#/components/schemas/{schema_name}"}
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": f"Result of {tool.name}",
                        "content": {
                            "application/json": {
                                "schema": {"type": "object", "additionalProperties": True}
                            }
                        },
                    }
                },
            }
        }

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Video Expression Analyzer Agent Tools",
            "version": "0.1.0",
            "description": (
                "Universal REST/OpenAPI tool definitions for video facial expression "
                "analysis, peak querying, keyframe extraction, and adaptive video rendering."
            ),
        },
        "servers": [{"url": server_url}],
        "paths": paths,
        "components": {"schemas": schemas},
    }


# ---------------------------------------------------------------------------
# Dispatcher & AgentToolkit
# ---------------------------------------------------------------------------


def _coerce_arguments(arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return {}
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("JSON tool arguments must decode to an object.")
        return parsed
    if isinstance(arguments, dict):
        return arguments
    raise ValueError(f"Unsupported arguments type: {type(arguments).__name__}")


def _to_json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def dispatch_tool_call(
    name: str, arguments: dict[str, Any] | str | None = None
) -> dict[str, Any]:
    """Validate arguments with Pydantic, invoke the requested tool, and return JSON-safe dict."""
    tool = TOOL_MAP.get(name)
    if tool is None:
        valid = ", ".join(TOOL_MAP.keys())
        raise ValueError(f"Unknown tool {name!r}. Available tools: {valid}")

    try:
        parsed_args = _coerce_arguments(arguments)
        validated = tool.input_model.model_validate(parsed_args)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"Invalid arguments for {name}: {exc}") from exc

    result = tool.handler(validated)
    return _to_json_safe(result)


class AgentToolkit:
    """High-level toolkit for Python callers and LLM Agent SDK tool loops."""

    def openai_tools(self) -> list[dict[str, Any]]:
        return get_openai_tools()

    def anthropic_tools(self) -> list[dict[str, Any]]:
        return get_anthropic_tools()

    def gemini_tools(self) -> list[dict[str, Any]]:
        return get_gemini_tools()

    def openapi_schema(self, server_url: str = "http://127.0.0.1:8000") -> dict[str, Any]:
        return get_openapi_tool_schema(server_url=server_url)

    def call(
        self, name: str, arguments: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        return dispatch_tool_call(name, arguments)

    def safe_call(
        self, name: str, arguments: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        """Execute a tool and catch errors into a structured payload for LLM tool loops."""
        try:
            return {"ok": True, "result": dispatch_tool_call(name, arguments)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # Convenience direct methods
    def analyze_video(self, **kwargs: Any) -> dict[str, Any]:
        return dispatch_tool_call("analyze_video", kwargs)

    def get_job_status(self, job_id: str, include_summary: bool = True) -> dict[str, Any]:
        return dispatch_tool_call(
            "get_job_status", {"job_id": job_id, "include_summary": include_summary}
        )

    def list_jobs(self, limit: int = 20) -> dict[str, Any]:
        return dispatch_tool_call("list_jobs", {"limit": limit})

    def get_emotion_timeline(
        self,
        job_id: str,
        start_sec: float | None = None,
        end_sec: float | None = None,
        max_points: int = 120,
    ) -> dict[str, Any]:
        return dispatch_tool_call(
            "get_emotion_timeline",
            {
                "job_id": job_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "max_points": max_points,
            },
        )

    def query_emotion_peaks(
        self, job_id: str, emotion: str | None = None, top_k: int = 5
    ) -> dict[str, Any]:
        return dispatch_tool_call(
            "query_emotion_peaks",
            {"job_id": job_id, "emotion": emotion, "top_k": top_k},
        )

    def extract_expression_frame(
        self,
        job_id: str,
        time_sec: float,
        annotated: bool = True,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        return dispatch_tool_call(
            "extract_expression_frame",
            {
                "job_id": job_id,
                "time_sec": time_sec,
                "annotated": annotated,
                "include_base64": include_base64,
            },
        )

    def render_annotated_video(self, **kwargs: Any) -> dict[str, Any]:
        return dispatch_tool_call("render_annotated_video", kwargs)

    def summarize_video_emotions(self, job_id: str) -> dict[str, Any]:
        return dispatch_tool_call("summarize_video_emotions", {"job_id": job_id})

    # Provider response adapters
    def handle_openai_tool_call(self, tool_call: Any) -> dict[str, Any]:
        """Handle an OpenAI tool_call object or dict and return a role='tool' message."""
        if isinstance(tool_call, dict):
            call_id = tool_call.get("id", "")
            fn = tool_call.get("function", {})
            name = fn.get("name", "")
            arguments = fn.get("arguments", {})
        else:
            call_id = getattr(tool_call, "id", "")
            fn = getattr(tool_call, "function", None)
            name = getattr(fn, "name", "")
            arguments = getattr(fn, "arguments", {})

        payload = self.safe_call(name, arguments)
        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload, ensure_ascii=False),
        }

    def handle_anthropic_tool_use(self, tool_use_block: Any) -> dict[str, Any]:
        """Handle an Anthropic tool_use block and return a tool_result content block."""
        if isinstance(tool_use_block, dict):
            use_id = tool_use_block.get("id", "")
            name = tool_use_block.get("name", "")
            arguments = tool_use_block.get("input", {})
        else:
            use_id = getattr(tool_use_block, "id", "")
            name = getattr(tool_use_block, "name", "")
            arguments = getattr(tool_use_block, "input", {})

        payload = self.safe_call(name, arguments)
        return {
            "type": "tool_result",
            "tool_use_id": use_id,
            "is_error": not payload.get("ok", False),
            "content": json.dumps(payload, ensure_ascii=False),
        }

    def handle_gemini_function_call(self, function_call: Any) -> dict[str, Any]:
        """Handle a Gemini function_call object/dict and return a function_response part."""
        if isinstance(function_call, dict):
            name = function_call.get("name", "")
            arguments = function_call.get("args", {})
        else:
            name = getattr(function_call, "name", "")
            arguments = dict(getattr(function_call, "args", {}) or {})

        payload = self.safe_call(name, arguments)
        return {
            "function_response": {
                "name": name,
                "response": payload,
            }
        }

    def as_langchain_tools(self) -> list[dict[str, Any]]:
        """Return lightweight tool specs with bound callables for LangChain/custom agents."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "args_schema": tool.input_model,
                "func": lambda _name=tool.name, **kw: dispatch_tool_call(_name, kw),
            }
            for tool in TOOL_DEFINITIONS
        ]
