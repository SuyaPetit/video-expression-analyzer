"""FastAPI application providing REST, SSE, HTTP Range video streaming, and Agent endpoints."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vea.integrations.agent_installer import (
    build_universal_agent_prompt,
    detect_agent_clients,
    get_mcp_http_status,
    install_agent_client,
    resolve_mcp_command,
    start_mcp_http,
    stop_mcp_http,
    uninstall_agent_client,
)
from vea.integrations.agent_tools import (
    _downsample_frames,
    dispatch_tool_call,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
    get_openapi_tool_schema,
)
from vea.models import (
    DEFAULT_EMOTIONS,
    AnalysisConfig,
    EmotionSpec,
    RenderConfig,
    resolve_render_layout,
)
from vea.storage import (
    PROJECT_ROOT,
    create_job_id,
    get_job_dir,
    list_jobs as storage_list_jobs,
    load_job_status,
    load_result,
    save_job_status,
    save_result,
)

# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class CreateJobRequest(BaseModel):
    source_path: str
    backend: Literal["local", "openai_compat", "anthropic", "gemini"] = "local"
    sample_fps: float = Field(default=2.0, gt=0.0, le=30.0)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    model: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    emotions: list[EmotionSpec] | None = None
    enable_asr: bool = False


class RenderJobRequest(BaseModel):
    layout_mode: Literal[
        "auto",
        "landscape_bottom",
        "portrait_side",
        "portrait_bottom",
        "vertical_3panel",
    ] = "auto"
    width: int | None = Field(default=None, ge=320, le=3840)
    height: int | None = Field(default=None, ge=320, le=3840)
    fps: int = Field(default=24, ge=1, le=60)
    include_audio: bool = True
    output_path: str | None = None


class AgentCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class AgentInstallRequest(BaseModel):
    client: str
    install_skill: bool = False


class AgentUninstallRequest(BaseModel):
    client: str


class McpHttpStartRequest(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8001, ge=1, le=65535)


# ---------------------------------------------------------------------------
# Background job runner & HTTP Range helper
# ---------------------------------------------------------------------------


def _run_analysis_background(job_id: str, config: AnalysisConfig) -> None:
    from vea.engine.pipeline import analyze_video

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
    except Exception as exc:
        save_job_status(
            job_id=job_id,
            status="failed",
            progress=1.0,
            stage="failed",
            message=str(exc),
        )


def _launch_analysis_thread(job_id: str, config: AnalysisConfig) -> None:
    save_job_status(
        job_id=job_id,
        status="queued",
        progress=0.0,
        stage="queued",
        message="Job queued",
        source_path=config.source_path,
    )
    thread = threading.Thread(
        target=_run_analysis_background,
        args=(job_id, config),
        daemon=True,
        name=f"vea-job-{job_id}",
    )
    thread.start()


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped or stripped.lower() in ("null", "none", "nan"):
        return None
    return float(stripped)


def _parse_bool(raw: str | bool | None, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _file_chunk_iterator(
    file_path: Path, start: int, end: int, chunk_size: int = 1024 * 256
) -> Iterator[bytes]:
    with file_path.open("rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            read_len = min(chunk_size, remaining)
            data = fh.read(read_len)
            if not data:
                break
            remaining -= len(data)
            yield data


def _serve_video_with_range(request: Request, file_path: Path) -> Response:
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video file not found: {file_path}")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise HTTPException(status_code=404, detail="Video file is empty.")

    media_type = mimetypes.guess_type(str(file_path))[0] or "video/mp4"
    range_header = request.headers.get("range")
    if not range_header:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        return StreamingResponse(
            _file_chunk_iterator(file_path, 0, file_size - 1),
            status_code=200,
            media_type=media_type,
            headers=headers,
        )

    match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    start_str, end_str = match.groups()
    if start_str == "" and end_str == "":
        raise HTTPException(status_code=416, detail="Empty Range header")

    if start_str == "":
        suffix_len = int(end_str)
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _file_chunk_iterator(file_path, start, end),
        status_code=206,
        media_type=media_type,
        headers=headers,
    )


def _resolve_venv_python() -> str:
    venv_win = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    venv_posix = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_win.exists():
        return str(venv_win)
    if venv_posix.exists():
        return str(venv_posix)
    return sys.executable


def _resolve_frontend_dist_dir() -> Path:
    try:
        from vea import runtime  # type: ignore[import-not-found]

        return Path(runtime.get_frontend_dist_dir())
    except ImportError:
        return Path(__file__).resolve().parents[3] / "frontend" / "dist"


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the Video Expression Analyzer FastAPI app."""
    application = FastAPI(
        title="Video Expression Analyzer API",
        version="0.1.0",
        description=(
            "Multimodal AI Video Expression & Emotion Analyzer REST, SSE, "
            "HTTP Range streaming, and LLM Agent integration API."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "video-expression-analyzer",
            "version": "0.1.0",
            "emotions_count": len(DEFAULT_EMOTIONS),
        }

    @application.get("/api/v1/emotions/default")
    async def get_default_emotions() -> list[dict[str, Any]]:
        return [e.model_dump() for e in DEFAULT_EMOTIONS]

    @application.post("/api/v1/jobs")
    async def create_job(req: CreateJobRequest) -> dict[str, str]:
        src = Path(req.source_path)
        if not src.exists() or not src.is_file():
            raise HTTPException(
                status_code=400, detail=f"Video file not found: {req.source_path}"
            )

        job_id = create_job_id()
        config = AnalysisConfig(
            source_path=str(src.resolve()),
            backend=req.backend,
            sample_fps=req.sample_fps,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            model=req.model,
            api_base=req.api_base,
            api_key=req.api_key,
            emotions=req.emotions,
            enable_asr=req.enable_asr,
        )
        _launch_analysis_thread(job_id, config)
        return {"job_id": job_id, "status": "queued"}

    @application.post("/api/v1/jobs/upload")
    async def upload_job(
        file: UploadFile = File(...),
        backend: str = Form("local"),
        sample_fps: str = Form("2.0"),
        start_sec: str | None = Form(None),
        end_sec: str | None = Form(None),
        model: str | None = Form(None),
        api_base: str | None = Form(None),
        api_key: str | None = Form(None),
        enable_asr: str = Form("false"),
    ) -> dict[str, str]:
        if backend not in ("local", "openai_compat", "anthropic", "gemini"):
            raise HTTPException(status_code=400, detail=f"Invalid backend: {backend}")

        try:
            parsed_fps = float(sample_fps)
            parsed_start = _parse_optional_float(start_sec)
            parsed_end = _parse_optional_float(end_sec)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid numeric parameter: {exc}")

        if parsed_fps <= 0 or parsed_fps > 30:
            raise HTTPException(status_code=400, detail="sample_fps must be within (0, 30].")

        job_id = create_job_id()
        job_dir = get_job_dir(job_id)
        raw_name = Path(file.filename or "uploaded_video.mp4").name
        safe_name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", raw_name) or "upload.mp4"
        dest_path = job_dir / safe_name

        try:
            with dest_path.open("wb") as out_fh:
                shutil.copyfileobj(file.file, out_fh)
        finally:
            await file.close()

        config = AnalysisConfig(
            source_path=str(dest_path.resolve()),
            backend=backend,  # type: ignore[arg-type]
            sample_fps=parsed_fps,
            start_sec=parsed_start,
            end_sec=parsed_end,
            model=model or None,
            api_base=api_base or None,
            api_key=api_key or None,
            enable_asr=_parse_bool(enable_asr, default=False),
        )
        _launch_analysis_thread(job_id, config)
        return {"job_id": job_id, "status": "queued"}

    @application.get("/api/v1/jobs")
    async def list_all_jobs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        return storage_list_jobs(limit=limit)

    @application.get("/api/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        try:
            status = load_job_status(job_id)
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if status is None and result is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        payload: dict[str, Any] = dict(
            status
            or {
                "job_id": job_id,
                "status": "completed",
                "progress": 1.0,
                "stage": "completed",
                "message": "Completed",
            }
        )
        if result is not None:
            payload["result"] = result.model_dump()
        return payload

    @application.get("/api/v1/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        try:
            initial = load_job_status(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if initial is None and load_result(job_id) is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        async def _event_generator():
            last_signature: str | None = None
            idle_ticks = 0
            while True:
                try:
                    status = load_job_status(job_id)
                except (OSError, json.JSONDecodeError):
                    await asyncio.sleep(0.1)
                    continue
                if status is None:
                    result = load_result(job_id)
                    if result is not None:
                        status = {
                            "job_id": job_id,
                            "status": "completed",
                            "progress": 1.0,
                            "stage": "completed",
                            "message": "Analysis completed",
                        }
                    else:
                        break

                event_obj = {
                    "job_id": job_id,
                    "status": status.get("status", "unknown"),
                    "progress": float(status.get("progress", 0.0)),
                    "stage": status.get("stage", ""),
                    "message": status.get("message", ""),
                }
                sig = json.dumps(event_obj, ensure_ascii=False, sort_keys=True)
                if sig != last_signature:
                    yield f"data: {sig}\n\n"
                    last_signature = sig
                    idle_ticks = 0
                else:
                    idle_ticks += 1
                    if idle_ticks >= 20:
                        yield ": keepalive\n\n"
                        idle_ticks = 0

                if event_obj["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/v1/jobs/{job_id}/timeline")
    async def get_job_timeline(
        job_id: str,
        start: float | None = Query(default=None, ge=0.0),
        end: float | None = Query(default=None, ge=0.0),
        max_points: int = Query(default=200, ge=1, le=2000),
    ) -> dict[str, Any]:
        try:
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis result not found: {job_id}")

        frames = result.frames
        if start is not None:
            frames = [f for f in frames if f.time_sec >= start]
        if end is not None:
            frames = [f for f in frames if f.time_sec <= end]
        sampled = _downsample_frames(frames, max_points)
        return {
            "job_id": result.job_id,
            "duration_sec": result.duration_sec,
            "emotions": [e.model_dump() for e in result.emotions],
            "total_frames": len(frames),
            "returned_frames": len(sampled),
            "frames": [f.model_dump() for f in sampled],
        }

    @application.get("/api/v1/jobs/{job_id}/peaks")
    async def get_job_peaks(
        job_id: str,
        emotion: str | None = Query(default=None),
        top_k: int = Query(default=5, ge=1, le=50),
    ) -> list[dict[str, Any]]:
        from vea.engine.pipeline import query_emotion_peaks

        try:
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis result not found: {job_id}")

        clean_emotion = emotion.strip() if emotion and emotion.strip() else None
        return query_emotion_peaks(result, emotion=clean_emotion, top_k=top_k)

    @application.get("/api/v1/jobs/{job_id}/frame")
    async def get_job_frame(
        job_id: str,
        time_sec: float = Query(default=0.0, ge=0.0),
        annotated: bool = Query(default=True),
    ) -> Response:
        from vea.engine.pipeline import extract_expression_frame

        try:
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis result not found: {job_id}")

        png_bytes = extract_expression_frame(
            result, time_sec=time_sec, annotated=annotated
        )
        return Response(content=png_bytes, media_type="image/png")

    @application.post("/api/v1/jobs/{job_id}/render")
    async def render_job_video(
        job_id: str,
        req: RenderJobRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        from vea.engine.renderer import render_annotated_video

        try:
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if result is None:
            raise HTTPException(status_code=404, detail=f"Analysis result not found: {job_id}")

        body = req or RenderJobRequest()
        render_cfg = RenderConfig(
            layout_mode=body.layout_mode,
            width=body.width,
            height=body.height,
            fps=body.fps,
            include_audio=body.include_audio,
            output_path=body.output_path,
        )
        eff_mode, out_w, out_h = resolve_render_layout(
            render_cfg, result.width, result.height
        )
        output_path = render_annotated_video(result, render_config=render_cfg)
        existing = load_job_status(job_id) or {}
        save_job_status(
            job_id=job_id,
            status=existing.get("status", "completed"),
            progress=existing.get("progress", 1.0),
            stage=existing.get("stage", "completed"),
            message=f"Rendered {eff_mode} MP4 ({out_w}x{out_h})",
            output_video_path=output_path,
        )
        return {
            "output_path": output_path,
            "download_url": f"/api/v1/jobs/{job_id}/rendered-video",
            "layout_mode": eff_mode,
            "width": out_w,
            "height": out_h,
        }

    @application.get("/api/v1/jobs/{job_id}/video")
    async def stream_source_video(job_id: str, request: Request) -> Response:
        try:
            status = load_job_status(job_id)
            result = load_result(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        source_path = (
            (result.source_path if result else None)
            or (status.get("source_path") if status else None)
        )
        if not source_path:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return _serve_video_with_range(request, Path(source_path))

    @application.get("/api/v1/jobs/{job_id}/rendered-video")
    async def stream_rendered_video(job_id: str, request: Request) -> Response:
        try:
            status = load_job_status(job_id)
            job_dir = get_job_dir(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        out_path_str = status.get("output_video_path") if status else None
        candidates = []
        if out_path_str:
            candidates.append(Path(out_path_str))
        candidates.append(job_dir / "rendered.mp4")

        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return _serve_video_with_range(request, candidate)

        raise HTTPException(
            status_code=404,
            detail=f"Rendered video not found for job {job_id}. Call POST /api/v1/jobs/{job_id}/render first.",
        )

    @application.get("/api/v1/agent/tools")
    async def get_agent_tools(
        format: Literal["openai", "anthropic", "gemini", "openapi"] = Query(default="openai"),
    ) -> Any:
        if format == "openai":
            return get_openai_tools()
        if format == "anthropic":
            return get_anthropic_tools()
        if format == "gemini":
            return get_gemini_tools()
        return get_openapi_tool_schema()

    @application.post("/api/v1/agent/call")
    async def call_agent_tool(req: AgentCallRequest) -> dict[str, Any]:
        try:
            return dispatch_tool_call(req.name, req.arguments)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @application.get("/api/v1/agent/mcp-config")
    async def get_mcp_config() -> dict[str, Any]:
        cmd = resolve_mcp_command()
        exe_path = cmd["command"]
        is_cli_exe = Path(exe_path).name.lower().startswith("vea-cli")
        stdio_entry: dict[str, Any] = {
            "command": exe_path,
            "args": list(cmd["args"]),
        }
        if not is_cli_exe:
            stdio_entry["env"] = {"PYTHONUTF8": "1"}

        http_args = (
            ["mcp", "--transport", "streamable-http", "--port", "8001"]
            if is_cli_exe
            else ["-m", "vea", "mcp", "--transport", "streamable-http", "--port", "8001"]
        )
        return {
            "python_executable": exe_path,
            "server_name": "video-expression-analyzer",
            "claude_desktop": {
                "mcpServers": {
                    "video-expression-analyzer": stdio_entry,
                }
            },
            "claude_code": {
                "mcpServers": {
                    "video-expression-analyzer": stdio_entry,
                }
            },
            "cursor": {
                "mcpServers": {
                    "video-expression-analyzer": stdio_entry,
                }
            },
            "windsurf": {
                "mcpServers": {
                    "video-expression-analyzer": stdio_entry,
                }
            },
            "antigravity": {
                "mcpServers": {
                    "video-expression-analyzer": stdio_entry,
                }
            },
            "streamable_http": {
                "command": exe_path,
                "args": http_args,
                "url": "http://127.0.0.1:8001/mcp",
            },
        }

    @application.get("/api/v1/agent/clients")
    async def get_agent_clients() -> dict[str, Any]:
        return {
            "clients": detect_agent_clients(),
            "active_command": resolve_mcp_command(),
        }

    @application.post("/api/v1/agent/install")
    async def install_agent(req: AgentInstallRequest) -> dict[str, Any]:
        try:
            return install_agent_client(req.client, install_skill=req.install_skill)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @application.post("/api/v1/agent/uninstall")
    async def uninstall_agent(req: AgentUninstallRequest) -> dict[str, Any]:
        try:
            return uninstall_agent_client(req.client)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @application.get("/api/v1/agent/mcp-http/status")
    async def mcp_http_status() -> dict[str, Any]:
        return get_mcp_http_status()

    @application.post("/api/v1/agent/mcp-http/start")
    async def mcp_http_start(req: McpHttpStartRequest | None = Body(default=None)) -> dict[str, Any]:
        body = req or McpHttpStartRequest()
        return start_mcp_http(host=body.host, port=body.port)

    @application.post("/api/v1/agent/mcp-http/stop")
    async def mcp_http_stop() -> dict[str, Any]:
        return stop_mcp_http()

    @application.get("/api/v1/agent/quick-prompt")
    async def get_quick_prompt(request: Request) -> dict[str, Any]:
        api_base_url = str(request.base_url).rstrip("/")
        http_status = get_mcp_http_status()
        mcp_http_url = http_status.get("url") if http_status.get("running") else None
        return {
            "prompt": build_universal_agent_prompt(
                api_base_url=api_base_url,
                mcp_http_url=mcp_http_url,
            ),
            "api_base_url": api_base_url,
            "mcp_http_url": mcp_http_url,
        }

    # Static frontend serving (mounted if built at startup, plus dynamic fallback)
    dist_dir = _resolve_frontend_dist_dir()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @application.get("/", include_in_schema=False)
    async def serve_spa_root() -> Response:
        index_file = _resolve_frontend_dist_dir() / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file), media_type="text/html")
        return Response(
            content=json.dumps(
                {
                    "service": "video-expression-analyzer",
                    "message": "Frontend not built yet. Run 'npm run build' in frontend/ or access /docs.",
                },
                ensure_ascii=False,
            ),
            media_type="application/json",
        )

    @application.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")

        dist_root = _resolve_frontend_dist_dir().resolve()
        if dist_root.is_dir():
            target = (dist_root / full_path).resolve()
            if str(target).startswith(str(dist_root)) and target.is_file():
                return FileResponse(str(target))
            index_file = dist_root / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file), media_type="text/html")

        raise HTTPException(status_code=404, detail="Not found")

    return application


app = create_app()
