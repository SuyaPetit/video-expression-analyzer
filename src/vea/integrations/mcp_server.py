"""Model Context Protocol (MCP) server for Video Expression Analyzer."""

from __future__ import annotations

import argparse
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp<2.0
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from vea.integrations.agent_tools import dispatch_tool_call

mcp = MCPServer(
    name="video-expression-analyzer",
    instructions=(
        "Analyze facial expressions and 10-class emotions in videos, query emotion peaks "
        "and timelines, extract annotated keyframes, and render adaptive MP4 visualizations."
    ),
)


@mcp.tool()
def analyze_video(
    source_path: str,
    backend: Literal["local", "openai_compat", "anthropic", "gemini"] = "local",
    sample_fps: float = 2.0,
    start_sec: float | None = None,
    end_sec: float | None = None,
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    enable_asr: bool = False,
    run_async: bool = False,
) -> dict[str, Any]:
    """Analyze a local video file for face tracking and 10-class emotion timeline.

    Args:
        source_path: Local path to the video file (MP4, MOV, MKV, AVI, WebM).
        backend: Analysis backend ('local', 'openai_compat', 'anthropic', or 'gemini').
        sample_fps: Frame sampling rate in FPS (default 2.0).
        start_sec: Optional start trim timestamp in seconds.
        end_sec: Optional end trim timestamp in seconds.
        model: VLM model identifier for API backends (e.g. gpt-4o, qwen-vl-max).
        api_base: Custom OpenAI-compatible base URL (DashScope, Ollama, vLLM, etc.).
        api_key: Optional API key overriding environment variables.
        enable_asr: Transcribe speech audio when supported.
        run_async: Queue in background thread and return job_id immediately.
    """
    return dispatch_tool_call(
        "analyze_video",
        {
            "source_path": source_path,
            "backend": backend,
            "sample_fps": sample_fps,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "model": model,
            "api_base": api_base,
            "api_key": api_key,
            "enable_asr": enable_asr,
            "run_async": run_async,
        },
    )


@mcp.tool()
def get_job_status(job_id: str, include_summary: bool = True) -> dict[str, Any]:
    """Get execution status, progress, output paths, and summary for an analysis job."""
    return dispatch_tool_call(
        "get_job_status",
        {"job_id": job_id, "include_summary": include_summary},
    )


@mcp.tool()
def list_jobs(limit: int = 20) -> dict[str, Any]:
    """List saved video expression analysis jobs ordered newest first."""
    return dispatch_tool_call("list_jobs", {"limit": limit})


@mcp.tool()
def get_emotion_timeline(
    job_id: str,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_points: int = 120,
) -> dict[str, Any]:
    """Get the timestamped 10-emotion probability timeline for an analyzed video."""
    return dispatch_tool_call(
        "get_emotion_timeline",
        {
            "job_id": job_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "max_points": max_points,
        },
    )


@mcp.tool()
def query_emotion_peaks(
    job_id: str,
    emotion: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Query top-K peak timestamps for a specific emotion (e.g. '愤怒', '激动') or overall peak."""
    return dispatch_tool_call(
        "query_emotion_peaks",
        {"job_id": job_id, "emotion": emotion, "top_k": top_k},
    )


@mcp.tool()
def extract_expression_frame(
    job_id: str,
    time_sec: float,
    annotated: bool = True,
    include_base64: bool = False,
) -> dict[str, Any]:
    """Extract a PNG frame at time_sec with optional gold reticle + emotion badge overlay.

    Returns saved PNG path, emotion metadata, and optional base64 PNG string.
    """
    return dispatch_tool_call(
        "extract_expression_frame",
        {
            "job_id": job_id,
            "time_sec": time_sec,
            "annotated": annotated,
            "include_base64": include_base64,
        },
    )


@mcp.tool()
def render_annotated_video(
    job_id: str,
    layout_mode: Literal[
        "auto",
        "landscape_bottom",
        "portrait_side",
        "portrait_bottom",
        "vertical_3panel",
    ] = "auto",
    width: int | None = None,
    height: int | None = None,
    fps: int = 24,
    include_audio: bool = True,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Render an annotated MP4 visualization with adaptive layout and growing 100% emotion chart."""
    return dispatch_tool_call(
        "render_annotated_video",
        {
            "job_id": job_id,
            "layout_mode": layout_mode,
            "width": width,
            "height": height,
            "fps": fps,
            "include_audio": include_audio,
            "output_path": output_path,
        },
    )


@mcp.tool()
def summarize_video_emotions(job_id: str) -> dict[str, Any]:
    """Summarize dominant emotions, distribution averages, and key highlights for a job."""
    return dispatch_tool_call("summarize_video_emotions", {"job_id": job_id})


def build_mcp_http_app(
    host: str = "127.0.0.1",
    streamable_http_path: str = "/mcp",
    stateless_http: bool = False,
) -> Any:
    """Build the Starlette ASGI app for Streamable HTTP MCP transport."""
    if hasattr(mcp, "streamable_http_app"):
        try:
            return mcp.streamable_http_app(
                streamable_http_path=streamable_http_path,
                stateless_http=stateless_http,
                host=host,
            )
        except TypeError:
            return mcp.streamable_http_app()
    raise RuntimeError("Installed mcp package does not support streamable_http_app().")


def run_mcp_server(
    transport: Literal["stdio", "streamable-http", "sse"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8001,
) -> None:
    """Start the MCP server on the chosen transport."""
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=transport, host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vea-mcp",
        description="Run the Video Expression Analyzer MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP/SSE bind host.")
    parser.add_argument("--port", type=int, default=8001, help="HTTP/SSE bind port.")
    args = parser.parse_args(argv)
    run_mcp_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
