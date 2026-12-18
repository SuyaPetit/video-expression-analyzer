"""Unit and integration tests for 1-click AI Agent installer and Agent API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vea.api.app import create_app
from vea.integrations.agent_installer import (
    SERVER_KEY,
    SUPPORTED_CLIENTS,
    build_universal_agent_prompt,
    detect_agent_clients,
    get_mcp_http_status,
    install_agent_client,
    start_mcp_http,
    stop_mcp_http,
    uninstall_agent_client,
)


def test_detect_agent_clients_empty_and_malformed_json(tmp_path: Path) -> None:
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    home.mkdir()
    appdata.mkdir()

    clients = detect_agent_clients(base_home=home, appdata=appdata)
    assert [c["id"] for c in clients] == list(SUPPORTED_CLIENTS)
    assert all(c["installed"] is False for c in clients)
    assert all(c["config_exists"] is False for c in clients)
    assert all(c["client_detected"] is False for c in clients)

    # Create a malformed Cursor config and a detection folder for Windsurf
    cursor_cfg = home / ".cursor" / "mcp.json"
    cursor_cfg.parent.mkdir(parents=True, exist_ok=True)
    cursor_cfg.write_text("{not valid json", encoding="utf-8")

    (home / ".codeium" / "windsurf").mkdir(parents=True, exist_ok=True)

    clients_after = {c["id"]: c for c in detect_agent_clients(base_home=home, appdata=appdata)}
    assert clients_after["cursor"]["config_exists"] is True
    assert clients_after["cursor"]["client_detected"] is True
    assert clients_after["cursor"]["installed"] is False
    assert clients_after["cursor"]["parse_error"] is not None

    assert clients_after["windsurf"]["client_detected"] is True
    assert clients_after["windsurf"]["config_exists"] is False


@pytest.mark.parametrize("client_id", SUPPORTED_CLIENTS)
def test_install_and_uninstall_preserves_existing_entries_and_creates_backup(
    tmp_path: Path, client_id: str
) -> None:
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    home.mkdir()
    appdata.mkdir()

    # Discover target config path via detect_agent_clients
    initial = {c["id"]: c for c in detect_agent_clients(base_home=home, appdata=appdata)}
    target_info = initial[client_id]
    config_path = Path(target_info["config_path"])
    config_path.parent.mkdir(parents=True, exist_ok=True)

    original_payload = {
        "customSetting": {"enabled": True},
        "mcpServers": {
            "existing-tool": {
                "command": "npx",
                "args": ["-y", "some-existing-mcp"],
            }
        },
    }
    original_text = json.dumps(original_payload, ensure_ascii=False, indent=2)
    config_path.write_text(original_text, encoding="utf-8")

    install_res = install_agent_client(
        client_id,
        install_skill=True,
        base_home=home,
        appdata=appdata,
    )
    assert install_res["client"] == client_id
    assert install_res["installed"] is True
    assert install_res["config_path"] == str(config_path)

    # Verify .bak backup was created with the exact pre-install contents
    backup_path = Path(install_res["backup_path"])
    assert backup_path.exists()
    assert backup_path.name == config_path.name + ".bak"
    assert backup_path.read_text(encoding="utf-8") == original_text

    # Verify existing keys and existing mcpServers entry were preserved
    updated = json.loads(config_path.read_text(encoding="utf-8"))
    assert updated["customSetting"] == {"enabled": True}
    assert updated["mcpServers"]["existing-tool"] == {
        "command": "npx",
        "args": ["-y", "some-existing-mcp"],
    }
    assert SERVER_KEY in updated["mcpServers"]
    assert updated["mcpServers"][SERVER_KEY]["command"]
    assert "mcp" in updated["mcpServers"][SERVER_KEY]["args"]

    # Verify SKILL.md installation for clients that support skills
    if target_info["supports_skill"]:
        skill_path = Path(target_info["skill_path"])
        assert install_res["skill_installed"] is True
        assert skill_path.is_file()
        assert "video-expression-analyzer" in skill_path.read_text(encoding="utf-8")
    else:
        assert install_res["skill_installed"] is False

    # Verify detect_agent_clients reflects installed state
    detected = {c["id"]: c for c in detect_agent_clients(base_home=home, appdata=appdata)}
    assert detected[client_id]["installed"] is True
    assert detected[client_id]["current_entry"] == updated["mcpServers"][SERVER_KEY]
    assert detected[client_id]["skill_installed"] == target_info["supports_skill"]

    # Uninstall and verify .bak update + preservation of other mcpServers
    uninstall_res = uninstall_agent_client(client_id, base_home=home, appdata=appdata)
    assert uninstall_res["removed"] is True
    assert uninstall_res["installed"] is False
    assert Path(uninstall_res["backup_path"]).exists()

    after_uninstall = json.loads(config_path.read_text(encoding="utf-8"))
    assert after_uninstall["customSetting"] == {"enabled": True}
    assert "existing-tool" in after_uninstall["mcpServers"]
    assert SERVER_KEY not in after_uninstall["mcpServers"]

    # Second uninstall is a no-op
    noop_res = uninstall_agent_client(client_id, base_home=home, appdata=appdata)
    assert noop_res["removed"] is False


def test_install_skill_creates_backup_when_overwriting_existing_skill(tmp_path: Path) -> None:
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    home.mkdir()
    appdata.mkdir()

    skill_path = home / ".gemini" / "config" / "skills" / "video-expression-analyzer" / "SKILL.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    skill_path.write_text("# Old skill content\n", encoding="utf-8")

    res = install_agent_client("antigravity", install_skill=True, base_home=home, appdata=appdata)
    assert res["skill_installed"] is True
    assert res["skill_backup_path"] is not None
    assert Path(res["skill_backup_path"]).read_text(encoding="utf-8") == "# Old skill content\n"
    assert "Video Expression Analyzer" in skill_path.read_text(encoding="utf-8")


def test_install_unknown_client_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown agent client"):
        install_agent_client("unknown-client", base_home=tmp_path, appdata=tmp_path)


def test_build_universal_agent_prompt_includes_endpoints_and_tools() -> None:
    prompt = build_universal_agent_prompt(
        api_base_url="http://127.0.0.1:8000/",
        mcp_http_url="http://127.0.0.1:8001/mcp",
    )
    assert "http://127.0.0.1:8001/mcp" in prompt
    assert "http://127.0.0.1:8000/api/v1/jobs" in prompt
    assert "analyze_video" in prompt
    assert "summarize_video_emotions" in prompt


def test_fastapi_agent_installer_and_mcp_http_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VEA_DATA_DIR", str(tmp_path / "data"))
    # Ensure USERPROFILE / HOME / APPDATA resolve inside tmp_path if install/uninstall are called
    fake_home = tmp_path / "user_home"
    fake_appdata = tmp_path / "user_appdata"
    fake_home.mkdir()
    fake_appdata.mkdir()
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("APPDATA", str(fake_appdata))

    app = create_app()
    client = TestClient(app)

    r_clients = client.get("/api/v1/agent/clients")
    assert r_clients.status_code == 200
    clients_payload = r_clients.json()
    assert [c["id"] for c in clients_payload["clients"]] == list(SUPPORTED_CLIENTS)
    assert "command" in clients_payload["active_command"]
    assert isinstance(clients_payload["active_command"]["args"], list)

    r_prompt = client.get("/api/v1/agent/quick-prompt")
    assert r_prompt.status_code == 200
    prompt_payload = r_prompt.json()
    assert "prompt" in prompt_payload
    assert "analyze_video" in prompt_payload["prompt"]
    assert prompt_payload["api_base_url"].startswith("http://")

    r_status = client.get("/api/v1/agent/mcp-http/status")
    assert r_status.status_code == 200
    status_payload = r_status.json()
    assert status_payload["transport"] == "streamable-http"
    assert isinstance(status_payload["running"], bool)

    # Test API install/uninstall roundtrip safely isolated in fake_home/fake_appdata
    r_install = client.post(
        "/api/v1/agent/install",
        json={"client": "cursor", "install_skill": False},
    )
    assert r_install.status_code == 200
    assert r_install.json()["installed"] is True
    assert Path(r_install.json()["config_path"]).is_relative_to(fake_home)

    r_uninstall = client.post(
        "/api/v1/agent/uninstall",
        json={"client": "cursor"},
    )
    assert r_uninstall.status_code == 200
    assert r_uninstall.json()["removed"] is True


def test_mcp_http_background_start_and_stop() -> None:
    try:
        started = start_mcp_http(host="127.0.0.1", port=18801)
        assert started["running"] is True
        assert started["port"] is not None
        assert started["url"] == f"http://127.0.0.1:{started['port']}/mcp"

        cur = get_mcp_http_status()
        assert cur["running"] is True
        assert cur["port"] == started["port"]
    finally:
        stopped = stop_mcp_http()
        assert stopped["running"] is False
        assert stopped["url"] is None
