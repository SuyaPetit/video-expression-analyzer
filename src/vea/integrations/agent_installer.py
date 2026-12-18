"""One-click AI Agent installer, universal prompt builder, and background MCP HTTP manager."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vea.integrations.mcp_server import build_mcp_http_app

SERVER_KEY = "video-expression-analyzer"
SUPPORTED_CLIENTS = ("antigravity", "claude_desktop", "claude_code", "cursor", "windsurf")


@dataclass(frozen=True)
class _ClientSpec:
    client_id: str
    display_name: str
    config_rel_kind: str  # "home" | "appdata"
    config_rel_path: tuple[str, ...]
    detect_rel_kind: str  # "home" | "appdata"
    detect_rel_path: tuple[str, ...]
    skill_rel_path: tuple[str, ...] | None = None


_CLIENT_SPECS: dict[str, _ClientSpec] = {
    "antigravity": _ClientSpec(
        client_id="antigravity",
        display_name="Antigravity",
        config_rel_kind="home",
        config_rel_path=(".gemini", "antigravity", "mcp_config.json"),
        detect_rel_kind="home",
        detect_rel_path=(".gemini", "antigravity"),
        skill_rel_path=(".gemini", "config", "skills", "video-expression-analyzer", "SKILL.md"),
    ),
    "claude_desktop": _ClientSpec(
        client_id="claude_desktop",
        display_name="Claude Desktop",
        config_rel_kind="appdata",
        config_rel_path=("Claude", "claude_desktop_config.json"),
        detect_rel_kind="appdata",
        detect_rel_path=("Claude",),
        skill_rel_path=None,
    ),
    "claude_code": _ClientSpec(
        client_id="claude_code",
        display_name="Claude Code",
        config_rel_kind="home",
        config_rel_path=(".claude.json",),
        detect_rel_kind="home",
        detect_rel_path=(".claude",),
        skill_rel_path=(".claude", "skills", "video-expression-analyzer", "SKILL.md"),
    ),
    "cursor": _ClientSpec(
        client_id="cursor",
        display_name="Cursor",
        config_rel_kind="home",
        config_rel_path=(".cursor", "mcp.json"),
        detect_rel_kind="home",
        detect_rel_path=(".cursor",),
        skill_rel_path=None,
    ),
    "windsurf": _ClientSpec(
        client_id="windsurf",
        display_name="Windsurf",
        config_rel_kind="home",
        config_rel_path=(".codeium", "windsurf", "mcp_config.json"),
        detect_rel_kind="home",
        detect_rel_path=(".codeium", "windsurf"),
        skill_rel_path=None,
    ),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_roots(base_home: Path | None = None, appdata: Path | None = None) -> tuple[Path, Path]:
    home = Path(base_home) if base_home is not None else Path.home()
    if appdata is not None:
        appdata_dir = Path(appdata)
    else:
        env_appdata = os.environ.get("APPDATA")
        appdata_dir = Path(env_appdata) if env_appdata else (home / "AppData" / "Roaming")
    return home, appdata_dir


def _resolve_client_paths(
    spec: _ClientSpec,
    base_home: Path | None = None,
    appdata: Path | None = None,
) -> tuple[Path, Path, Path | None]:
    home, appdata_dir = _resolve_roots(base_home=base_home, appdata=appdata)
    cfg_root = home if spec.config_rel_kind == "home" else appdata_dir
    det_root = home if spec.detect_rel_kind == "home" else appdata_dir
    config_path = cfg_root.joinpath(*spec.config_rel_path)
    detect_path = det_root.joinpath(*spec.detect_rel_path)
    skill_path = home.joinpath(*spec.skill_rel_path) if spec.skill_rel_path else None
    return config_path, detect_path, skill_path


def _resolve_source_skill_path() -> Path:
    try:
        from vea import runtime  # type: ignore[import-not-found]

        return Path(runtime.get_agent_skill_path())
    except ImportError:
        return _repo_root() / "agent-skill" / "SKILL.md"


def resolve_mcp_command() -> dict[str, Any]:
    """Resolve the cleanest MCP stdio command for the current runtime (frozen EXE or Python venv)."""
    try:
        from vea import runtime  # type: ignore[import-not-found]

        cmd = runtime.get_cli_executable_command()
        if isinstance(cmd, dict) and cmd.get("command") and isinstance(cmd.get("args"), list):
            return {"command": str(cmd["command"]), "args": [str(a) for a in cmd["args"]]}
    except ImportError:
        pass

    dist_cli = _repo_root() / "dist" / "VideoExpressionAnalyzer" / "vea-cli.exe"
    if getattr(sys, "frozen", False):
        sibling_cli = Path(sys.executable).resolve().parent / "vea-cli.exe"
        if sibling_cli.exists():
            return {"command": str(sibling_cli), "args": ["mcp"]}
    if dist_cli.exists():
        return {"command": str(dist_cli), "args": ["mcp"]}

    return {"command": sys.executable, "args": ["-m", "vea", "mcp"]}


def _build_server_entry() -> dict[str, Any]:
    cmd = resolve_mcp_command()
    entry: dict[str, Any] = {
        "command": cmd["command"],
        "args": list(cmd["args"]),
    }
    exe_name = Path(cmd["command"]).name.lower()
    if "python" in exe_name:
        entry["env"] = {"PYTHONUTF8": "1"}
    return entry


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")
    return parsed


def _write_json_dict(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(rendered, encoding="utf-8")


def _backup_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    backup_path = path.with_name(path.name + ".bak")
    shutil.copy2(path, backup_path)
    return str(backup_path)


def _get_spec(client_id: str) -> _ClientSpec:
    spec = _CLIENT_SPECS.get(client_id)
    if spec is None:
        supported = ", ".join(SUPPORTED_CLIENTS)
        raise ValueError(f"Unknown agent client {client_id!r}. Supported: {supported}")
    return spec


def detect_agent_clients(
    base_home: Path | None = None,
    appdata: Path | None = None,
) -> list[dict[str, Any]]:
    """Safely detect supported local AI Agent clients and VEA MCP installation state."""
    results: list[dict[str, Any]] = []
    for client_id in SUPPORTED_CLIENTS:
        spec = _CLIENT_SPECS[client_id]
        config_path, detect_path, skill_path = _resolve_client_paths(
            spec, base_home=base_home, appdata=appdata
        )
        config_exists = config_path.is_file()
        client_detected = config_exists or detect_path.exists()
        installed = False
        current_entry: dict[str, Any] | None = None
        parse_error: str | None = None

        if config_exists:
            try:
                data = _read_json_dict(config_path)
                servers = data.get("mcpServers")
                if isinstance(servers, dict) and SERVER_KEY in servers:
                    installed = True
                    if isinstance(servers[SERVER_KEY], dict):
                        current_entry = servers[SERVER_KEY]
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                parse_error = str(exc)

        skill_installed = bool(skill_path is not None and skill_path.is_file())
        results.append(
            {
                "id": spec.client_id,
                "name": spec.display_name,
                "config_path": str(config_path),
                "config_exists": config_exists,
                "client_detected": client_detected,
                "installed": installed,
                "supports_skill": skill_path is not None,
                "skill_path": str(skill_path) if skill_path is not None else None,
                "skill_installed": skill_installed,
                "current_entry": current_entry,
                "parse_error": parse_error,
            }
        )
    return results


def install_agent_client(
    client_id: str,
    install_skill: bool = False,
    base_home: Path | None = None,
    appdata: Path | None = None,
) -> dict[str, Any]:
    """Install VEA into a client's MCP JSON config (preserving existing entries & creating .bak)."""
    spec = _get_spec(client_id)
    config_path, _, skill_path = _resolve_client_paths(
        spec, base_home=base_home, appdata=appdata
    )

    data = _read_json_dict(config_path) if config_path.exists() else {}
    existing_servers = data.get("mcpServers")
    if existing_servers is None:
        servers: dict[str, Any] = {}
    elif isinstance(existing_servers, dict):
        servers = dict(existing_servers)
    else:
        raise ValueError(
            f"'mcpServers' in {config_path} must be a JSON object, got {type(existing_servers).__name__}"
        )

    backup_path = _backup_file(config_path)
    entry = _build_server_entry()
    servers[SERVER_KEY] = entry
    data["mcpServers"] = servers
    _write_json_dict(config_path, data)

    skill_installed = False
    skill_backup_path: str | None = None
    if install_skill and skill_path is not None:
        src_skill = _resolve_source_skill_path()
        if not src_skill.is_file():
            raise FileNotFoundError(f"Source SKILL.md not found at: {src_skill}")
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        skill_backup_path = _backup_file(skill_path)
        shutil.copy2(src_skill, skill_path)
        skill_installed = True
    elif skill_path is not None:
        skill_installed = skill_path.is_file()

    return {
        "client": spec.client_id,
        "name": spec.display_name,
        "installed": True,
        "config_path": str(config_path),
        "backup_path": backup_path,
        "skill_installed": skill_installed,
        "skill_path": str(skill_path) if skill_path is not None else None,
        "skill_backup_path": skill_backup_path,
        "server_entry": entry,
    }


def uninstall_agent_client(
    client_id: str,
    base_home: Path | None = None,
    appdata: Path | None = None,
) -> dict[str, Any]:
    """Remove VEA from a client's MCP JSON config (preserving other entries & creating .bak)."""
    spec = _get_spec(client_id)
    config_path, _, skill_path = _resolve_client_paths(
        spec, base_home=base_home, appdata=appdata
    )

    removed = False
    backup_path: str | None = None
    if config_path.exists():
        data = _read_json_dict(config_path)
        servers = data.get("mcpServers")
        if isinstance(servers, dict) and SERVER_KEY in servers:
            backup_path = _backup_file(config_path)
            updated_servers = dict(servers)
            updated_servers.pop(SERVER_KEY, None)
            data["mcpServers"] = updated_servers
            _write_json_dict(config_path, data)
            removed = True

    return {
        "client": spec.client_id,
        "name": spec.display_name,
        "installed": False,
        "removed": removed,
        "config_path": str(config_path),
        "backup_path": backup_path,
        "skill_path": str(skill_path) if skill_path is not None else None,
    }


def build_universal_agent_prompt(api_base_url: str, mcp_http_url: str | None = None) -> str:
    """Build a concise, paste-ready Markdown integration card for any LLM Agent or chat UI."""
    base = api_base_url.rstrip("/")
    mcp_line = (
        f"- **Streamable HTTP MCP（当前运行中）**: `{mcp_http_url}`"
        if mcp_http_url
        else f"- **Streamable HTTP MCP（未启动，可在工作台一键启动或运行 CLI）**: `http://127.0.0.1:8001/mcp`"
    )
    cmd = resolve_mcp_command()
    cmd_str = " ".join([cmd["command"], *cmd["args"]])

    return "\n".join(
        [
            "# Video Expression Analyzer (`vea`) · Agent 接入卡片",
            "",
            "你现在可以调用 **Video Expression Analyzer (VEA)** 分析本地视频中的人脸追踪、10 类微情绪时间轴、高光时刻与自适应标注视频导出。",
            "",
            "## 1. 连接端点",
            mcp_line,
            f"- **MCP stdio 命令**: `{cmd_str}`",
            f"- **REST API Base URL**: `{base}`",
            f"- **OpenAI / Anthropic / Gemini 工具 Schema**: `GET {base}/api/v1/agent/tools?format=openai`",
            "",
            "## 2. 可用工具（8 个标准 MCP / Function Calling 工具）",
            "1. `analyze_video(source_path, backend='local', sample_fps=2.0, start_sec=None, end_sec=None, run_async=False)` — 分析视频并生成 `job_id`",
            "2. `get_job_status(job_id, include_summary=True)` — 查询任务进度、路径与摘要",
            "3. `list_jobs(limit=20)` — 列出历史分析任务",
            "4. `get_emotion_timeline(job_id, start_sec=None, end_sec=None, max_points=120)` — 获取 10 类归一化情绪时间轴",
            "5. `query_emotion_peaks(job_id, emotion=None, top_k=5)` — 检索指定情绪峰值时刻",
            "6. `extract_expression_frame(job_id, time_sec, annotated=True, include_base64=False)` — 提取带金圈标注的关键帧 PNG",
            "7. `render_annotated_video(job_id, layout_mode='auto', fps=24, include_audio=True)` — 导出自适应可视化 MP4",
            "8. `summarize_video_emotions(job_id)` — 汇总情绪均值与主导表现",
            "",
            "## 3. REST API 常用请求",
            f"- 提交任务: `POST {base}/api/v1/jobs` (`{{\"source_path\": \"C:/path/video.mp4\", \"backend\": \"local\", \"sample_fps\": 2.0}}`)",
            f"- 统一调用任意工具: `POST {base}/api/v1/agent/call` (`{{\"name\": \"query_emotion_peaks\", \"arguments\": {{\"job_id\": \"...\", \"emotion\": \"愤怒\"}}}}`)",
            "",
            "## 4. 10 类中文微情绪词典",
            "`愤怒` · `急躁` · `激动` · `疑惑` · `戏谑` · `苦笑` · `专注` · `平静` · `认真` · `无奈`",
        ]
    )


# ---------------------------------------------------------------------------
# Background MCP Streamable HTTP Server Manager
# ---------------------------------------------------------------------------


def _pick_available_port(host: str, preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, preferred_port))
            return preferred_port
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ephemeral:
        ephemeral.bind((host, 0))
        return int(ephemeral.getsockname()[1])


class _McpHttpManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._host: str = "127.0.0.1"
        self._port: int | None = None
        self._error: str | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = bool(
                self._thread is not None
                and self._thread.is_alive()
                and self._server is not None
                and not getattr(self._server, "should_exit", False)
            )
            port = self._port if running else None
            url = f"http://{self._host}:{port}/mcp" if running and port is not None else None
            payload: dict[str, Any] = {
                "running": running,
                "url": url,
                "host": self._host,
                "port": port,
                "transport": "streamable-http",
            }
            if self._error and not running:
                payload["error"] = self._error
            return payload

    def start(self, host: str = "127.0.0.1", port: int = 8001) -> dict[str, Any]:
        import uvicorn

        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and self._server is not None
                and not getattr(self._server, "should_exit", False)
            ):
                return {
                    "running": True,
                    "url": f"http://{self._host}:{self._port}/mcp",
                    "host": self._host,
                    "port": self._port,
                    "transport": "streamable-http",
                }

            chosen_port = _pick_available_port(host, port)
            asgi_app = build_mcp_http_app(host=host, streamable_http_path="/mcp")

            class _ThreadedServer(uvicorn.Server):
                def install_signal_handlers(self) -> None:  # pragma: no cover - thread safety
                    return None

            config = uvicorn.Config(
                asgi_app,
                host=host,
                port=chosen_port,
                log_level="warning",
                access_log=False,
            )
            server = _ThreadedServer(config)
            self._error = None
            self._server = server
            self._host = host
            self._port = chosen_port

            def _runner() -> None:
                try:
                    server.run()
                except Exception as exc:  # pragma: no cover
                    self._error = str(exc)

            thread = threading.Thread(
                target=_runner,
                daemon=True,
                name=f"vea-mcp-http-{chosen_port}",
            )
            self._thread = thread
            thread.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if getattr(server, "started", False):
                break
            if not thread.is_alive():
                break
            time.sleep(0.05)

        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            server = self._server
            thread = self._thread
            if server is not None:
                server.should_exit = True

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._server = None
            self._thread = None
            self._port = None

        return self.status()


_MCP_HTTP_MANAGER = _McpHttpManager()


def start_mcp_http(host: str = "127.0.0.1", port: int = 8001) -> dict[str, Any]:
    """Start the background Streamable HTTP MCP server on a daemon thread."""
    return _MCP_HTTP_MANAGER.start(host=host, port=port)


def stop_mcp_http() -> dict[str, Any]:
    """Stop the background Streamable HTTP MCP server if running."""
    return _MCP_HTTP_MANAGER.stop()


def get_mcp_http_status() -> dict[str, Any]:
    """Return current status of the background Streamable HTTP MCP server."""
    return _MCP_HTTP_MANAGER.status()
