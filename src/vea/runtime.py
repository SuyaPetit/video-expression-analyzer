"""Runtime path resolution for development and PyInstaller frozen bundles."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def _get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_bundle_dir() -> Path:
    """Return the directory containing bundled read-only assets (_MEIPASS or repo root)."""
    if is_frozen():
        return Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    return _get_repo_root()


def get_app_dir() -> Path:
    """Return the application root directory (EXE parent when frozen, else repo root)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return _get_repo_root()


def get_data_dir() -> Path:
    """Return the writable data directory (respecting VEA_DATA_DIR env var first)."""
    override = os.environ.get("VEA_DATA_DIR")
    if override:
        return Path(override).resolve()
    return get_app_dir() / "data"


def get_frontend_dist_dir() -> Path:
    """Return the built frontend dist directory."""
    return get_bundle_dir() / "frontend" / "dist"


def get_agent_skill_path() -> Path:
    """Return the path to the bundled agent SKILL.md."""
    return get_bundle_dir() / "agent-skill" / "SKILL.md"


def get_yunet_model_path() -> Path:
    """Return the path to the YuNet face-detection ONNX model."""
    local_candidate = (
        Path(__file__).resolve().parent / "engine" / "assets" / "face_detection_yunet_2023mar.onnx"
    )
    if local_candidate.exists():
        return local_candidate
    return get_bundle_dir() / "vea" / "engine" / "assets" / "face_detection_yunet_2023mar.onnx"


def get_cli_executable_command() -> dict[str, object]:
    """Return the command + args dictionary used to launch the VEA MCP stdio server."""
    app_cli = get_app_dir() / "vea-cli.exe"
    dist_cli = _get_repo_root() / "dist" / "VideoExpressionAnalyzer" / "vea-cli.exe"

    if is_frozen():
        cli_exe = app_cli if app_cli.exists() else Path(sys.executable).resolve()
        return {"command": str(cli_exe), "args": ["mcp"]}
    if app_cli.exists():
        return {"command": str(app_cli), "args": ["mcp"]}
    if dist_cli.exists():
        return {"command": str(dist_cli), "args": ["mcp"]}
    return {"command": sys.executable, "args": ["-m", "vea", "mcp"]}
