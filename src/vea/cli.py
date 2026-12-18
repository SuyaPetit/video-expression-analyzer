"""Command-line interface for Video Expression Analyzer (vea)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vea.integrations.agent_tools import (
    dispatch_tool_call,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
    get_openapi_tool_schema,
)


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _cmd_analyze(args: argparse.Namespace) -> int:
    src = Path(args.source)
    if not src.exists():
        print(f"Error: video file not found: {args.source}", file=sys.stderr)
        return 1

    result = dispatch_tool_call(
        "analyze_video",
        {
            "source_path": str(src),
            "backend": args.backend,
            "sample_fps": args.fps,
            "start_sec": args.start,
            "end_sec": args.end,
            "model": args.model,
            "api_base": args.api_base,
            "api_key": args.api_key,
            "enable_asr": args.enable_asr,
            "run_async": False,
        },
    )

    if args.render:
        render_res = dispatch_tool_call(
            "render_annotated_video",
            {
                "job_id": result["job_id"],
                "layout_mode": args.layout,
                "fps": args.render_fps,
                "output_path": args.out,
            },
        )
        result["render"] = render_res

    _print_json(result)
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    res = dispatch_tool_call(
        "query_emotion_peaks",
        {
            "job_id": args.job_id,
            "emotion": args.emotion,
            "top_k": args.top_k,
        },
    )
    _print_json(res)
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    res = dispatch_tool_call(
        "render_annotated_video",
        {
            "job_id": args.job_id,
            "layout_mode": args.layout,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "include_audio": not args.no_audio,
            "output_path": args.out,
        },
    )
    _print_json(res)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.reload:
        uvicorn.run(
            "vea.api.app:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        from vea.api.app import app

        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            reload=False,
        )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from vea.integrations.mcp_server import run_mcp_server

    run_mcp_server(transport=args.transport, host=args.host, port=args.port)
    return 0


def _cmd_schemas(args: argparse.Namespace) -> int:
    fmt = args.format
    if fmt == "openai":
        _print_json(get_openai_tools())
    elif fmt == "anthropic":
        _print_json(get_anthropic_tools())
    elif fmt == "gemini":
        _print_json(get_gemini_tools())
    else:
        _print_json(get_openapi_tool_schema())
    return 0


def _cmd_install_agent(args: argparse.Namespace) -> int:
    from vea.integrations.agent_installer import (
        SUPPORTED_CLIENTS,
        install_agent_client,
        uninstall_agent_client,
    )

    targets = list(SUPPORTED_CLIENTS) if args.target == "all" else [args.target]
    results = []
    for client_id in targets:
        if args.uninstall:
            results.append(uninstall_agent_client(client_id))
        else:
            results.append(install_agent_client(client_id, install_skill=args.skill))

    _print_json(results[0] if len(results) == 1 else {"results": results})
    return 0


def _cmd_desktop(args: argparse.Namespace) -> int:
    from vea.desktop import main as desktop_main

    desktop_argv = ["--port", str(args.port)]
    if args.no_gui:
        desktop_argv.append("--no-gui")
    desktop_main(desktop_argv)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vea",
        description="Video Expression Analyzer CLI: analyze, query, render, serve REST/Web UI, and run MCP.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # vea analyze
    p_analyze = sub.add_parser("analyze", help="Analyze facial expressions in a video file.")
    p_analyze.add_argument("source", help="Path to local video file.")
    p_analyze.add_argument(
        "--backend",
        choices=["local", "openai_compat", "anthropic", "gemini"],
        default="local",
        help="Emotion inference backend (default: local).",
    )
    p_analyze.add_argument(
        "--fps", type=float, default=2.0, help="Sampling FPS (default: 2.0)."
    )
    p_analyze.add_argument("--start", type=float, default=None, help="Trim start (sec).")
    p_analyze.add_argument("--end", type=float, default=None, help="Trim end (sec).")
    p_analyze.add_argument("--model", default=None, help="VLM model name.")
    p_analyze.add_argument("--api-base", default=None, help="OpenAI-compatible API base URL.")
    p_analyze.add_argument("--api-key", default=None, help="API key override.")
    p_analyze.add_argument(
        "--enable-asr", action="store_true", help="Enable speech transcription if available."
    )
    p_analyze.add_argument(
        "--render", action="store_true", help="Render annotated MP4 immediately after analysis."
    )
    p_analyze.add_argument(
        "--layout",
        choices=[
            "auto",
            "landscape_bottom",
            "portrait_side",
            "portrait_bottom",
            "vertical_3panel",
        ],
        default="auto",
        help="Layout mode when --render is passed (default: auto).",
    )
    p_analyze.add_argument(
        "--render-fps", type=int, default=24, help="Rendered MP4 FPS (default: 24)."
    )
    p_analyze.add_argument("--out", default=None, help="Output MP4 path when --render is passed.")
    p_analyze.set_defaults(func=_cmd_analyze)

    # vea query
    p_query = sub.add_parser("query", help="Query top emotion peak moments for a job.")
    p_query.add_argument("job_id", help="Analyzed job ID.")
    p_query.add_argument("--emotion", default=None, help="Target emotion (e.g. 愤怒, 激动).")
    p_query.add_argument("--top-k", type=int, default=5, help="Number of peaks (default: 5).")
    p_query.set_defaults(func=_cmd_query)

    # vea render
    p_render = sub.add_parser("render", help="Render annotated MP4 visualization for a job.")
    p_render.add_argument("job_id", help="Analyzed job ID.")
    p_render.add_argument(
        "--layout",
        choices=[
            "auto",
            "landscape_bottom",
            "portrait_side",
            "portrait_bottom",
            "vertical_3panel",
        ],
        default="auto",
        help="Output layout mode (default: auto).",
    )
    p_render.add_argument("--width", type=int, default=None, help="Override output width.")
    p_render.add_argument("--height", type=int, default=None, help="Override output height.")
    p_render.add_argument("--fps", type=int, default=24, help="Output FPS (default: 24).")
    p_render.add_argument("--no-audio", action="store_true", help="Disable audio muxing.")
    p_render.add_argument("--out", default=None, help="Explicit output MP4 path.")
    p_render.set_defaults(func=_cmd_render)

    # vea serve
    p_serve = sub.add_parser("serve", help="Start FastAPI REST + Web Studio server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload.")
    p_serve.set_defaults(func=_cmd_serve)

    # vea mcp
    p_mcp = sub.add_parser("mcp", help="Start Model Context Protocol (MCP) server.")
    p_mcp.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    p_mcp.add_argument("--host", default="127.0.0.1", help="HTTP/SSE bind host.")
    p_mcp.add_argument("--port", type=int, default=8001, help="HTTP/SSE bind port.")
    p_mcp.set_defaults(func=_cmd_mcp)

    # vea schemas
    p_schemas = sub.add_parser("schemas", help="Print LLM agent tool schemas as JSON.")
    p_schemas.add_argument(
        "--format",
        choices=["openai", "anthropic", "gemini", "openapi"],
        default="openai",
        help="Target agent schema format (default: openai).",
    )
    p_schemas.set_defaults(func=_cmd_schemas)

    # vea install-agent
    p_install_agent = sub.add_parser(
        "install-agent",
        help="One-click install or uninstall VEA MCP server in local AI Agent clients.",
    )
    p_install_agent.add_argument(
        "--target",
        choices=[
            "antigravity",
            "claude_desktop",
            "claude_code",
            "cursor",
            "windsurf",
            "all",
        ],
        required=True,
        help="Target AI Agent client (or 'all').",
    )
    p_install_agent.add_argument(
        "--skill",
        action="store_true",
        help="Also install SKILL.md for clients that support Skills (Antigravity, Claude Code).",
    )
    p_install_agent.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove VEA from the target client's MCP configuration.",
    )
    p_install_agent.set_defaults(func=_cmd_install_agent)

    # vea desktop
    p_desktop = sub.add_parser(
        "desktop",
        help="Launch the desktop WebView studio window.",
    )
    p_desktop.add_argument("--port", type=int, default=8000, help="Preferred local server port (default: 8000).")
    p_desktop.add_argument(
        "--no-gui",
        action="store_true",
        help="Start backend server without opening GUI window (headless diagnostic mode).",
    )
    p_desktop.set_defaults(func=_cmd_desktop)

    return parser


def main(argv: list[str] | None = None) -> None:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        exit_code = args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
