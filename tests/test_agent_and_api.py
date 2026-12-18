"""Integration tests for LLM agent schemas, MCP server, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vea.api.app import create_app
from vea.integrations.agent_tools import (
    TOOL_DEFINITIONS,
    dispatch_tool_call,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
    get_openapi_tool_schema,
)
from vea.integrations.mcp_server import mcp

EXPECTED_TOOL_NAMES = {
    "analyze_video",
    "get_job_status",
    "list_jobs",
    "get_emotion_timeline",
    "query_emotion_peaks",
    "extract_expression_frame",
    "render_annotated_video",
    "summarize_video_emotions",
}


def _create_tiny_mp4(path: Path, width: int = 320, height: int = 180, fps: int = 15, seconds: float = 1.5) -> Path:
    """Create a valid H.264 MP4 clip with moving visual features for fast API/agent tests."""
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"

    total = int(fps * seconds)
    for idx in range(total):
        img = np.full((height, width, 3), 24, dtype=np.uint8)
        cx = int((width * 0.25) + (idx / max(1, total - 1)) * (width * 0.5))
        img[40:140, max(0, cx - 30) : min(width, cx + 30)] = (80 + idx * 4, 160, 210)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


def test_agent_tool_schemas_cover_all_8_tools() -> None:
    assert {t.name for t in TOOL_DEFINITIONS} == EXPECTED_TOOL_NAMES

    openai_tools = get_openai_tools()
    assert len(openai_tools) == 8
    assert {t["function"]["name"] for t in openai_tools} == EXPECTED_TOOL_NAMES
    render_openai = next(t for t in openai_tools if t["function"]["name"] == "render_annotated_video")
    assert "layout_mode" in render_openai["function"]["parameters"]["properties"]

    anthropic_tools = get_anthropic_tools()
    assert len(anthropic_tools) == 8
    assert {t["name"] for t in anthropic_tools} == EXPECTED_TOOL_NAMES
    assert all("input_schema" in t for t in anthropic_tools)

    gemini_tools = get_gemini_tools()
    assert len(gemini_tools) == 1
    decls = gemini_tools[0]["function_declarations"]
    assert len(decls) == 8
    assert {d["name"] for d in decls} == EXPECTED_TOOL_NAMES
    assert all(d["parameters"]["type"] == "OBJECT" for d in decls)

    openapi_doc = get_openapi_tool_schema()
    assert openapi_doc["openapi"] == "3.1.0"
    for name in EXPECTED_TOOL_NAMES:
        assert f"/api/v1/agent/tools/{name}" in openapi_doc["paths"]


def test_mcp_server_tools_and_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEA_DATA_DIR", str(tmp_path / "data"))

    async def _check_mcp():
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert names == EXPECTED_TOOL_NAMES
        res = await mcp.call_tool("list_jobs", {"limit": 5})
        return res

    mcp_res = asyncio.run(_check_mcp())
    assert mcp_res is not None

    clip = _create_tiny_mp4(tmp_path / "clip.mp4")
    analyzed = dispatch_tool_call(
        "analyze_video",
        {"source_path": str(clip), "backend": "local", "sample_fps": 2.0},
    )
    job_id = analyzed["job_id"]
    assert analyzed["status"] == "completed"
    assert analyzed["frame_count"] >= 2

    status = dispatch_tool_call("get_job_status", {"job_id": job_id})
    assert status["status"] == "completed"

    listed = dispatch_tool_call("list_jobs", {"limit": 10})
    assert any(j["job_id"] == job_id for j in listed["jobs"])

    timeline = dispatch_tool_call("get_emotion_timeline", {"job_id": job_id, "max_points": 50})
    assert len(timeline["frames"]) >= 2

    peaks = dispatch_tool_call("query_emotion_peaks", {"job_id": job_id, "top_k": 2})
    assert len(peaks["peaks"]) >= 1

    frame_res = dispatch_tool_call(
        "extract_expression_frame",
        {"job_id": job_id, "time_sec": 0.5, "annotated": True, "include_base64": True},
    )
    assert Path(frame_res["saved_path"]).exists()
    assert frame_res["image_base64"]

    summary_res = dispatch_tool_call("summarize_video_emotions", {"job_id": job_id})
    assert summary_res["summary"]["frame_count"] >= 2


def test_fastapi_endpoints_and_static_spa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEA_DATA_DIR", str(tmp_path / "data"))
    app = create_app()
    client = TestClient(app)

    # Health & default emotions
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["emotions_count"] == 10

    r_emotions = client.get("/api/v1/emotions/default")
    assert r_emotions.status_code == 200
    assert len(r_emotions.json()) == 10

    # Static frontend dist/index.html
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "text/html" in r_root.headers["content-type"]
    assert "<html" in r_root.text.lower()

    # Agent endpoints
    for fmt in ("openai", "anthropic", "gemini", "openapi"):
        r_tools = client.get(f"/api/v1/agent/tools?format={fmt}")
        assert r_tools.status_code == 200

    r_mcp = client.get("/api/v1/agent/mcp-config")
    assert r_mcp.status_code == 200
    assert r_mcp.json()["server_name"] == "video-expression-analyzer"

    r_call = client.post("/api/v1/agent/call", json={"name": "list_jobs", "arguments": {"limit": 5}})
    assert r_call.status_code == 200
    assert "jobs" in r_call.json()

    # Job submission, polling, timeline, peaks, frame, render, video range
    clip = _create_tiny_mp4(tmp_path / "api_clip.mp4")
    r_create = client.post(
        "/api/v1/jobs",
        json={"source_path": str(clip), "backend": "local", "sample_fps": 2.0},
    )
    assert r_create.status_code == 200
    job_id = r_create.json()["job_id"]

    job_data = None
    deadline = time.time() + 20.0
    while time.time() < deadline:
        r_get = client.get(f"/api/v1/jobs/{job_id}")
        assert r_get.status_code == 200
        job_data = r_get.json()
        if job_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.15)

    assert job_data is not None and job_data["status"] == "completed"
    assert "result" in job_data and len(job_data["result"]["frames"]) >= 2

    r_tl = client.get(f"/api/v1/jobs/{job_id}/timeline")
    assert r_tl.status_code == 200
    assert len(r_tl.json()["frames"]) >= 2

    r_peaks = client.get(f"/api/v1/jobs/{job_id}/peaks?top_k=3")
    assert r_peaks.status_code == 200
    assert len(r_peaks.json()) >= 1

    r_frame = client.get(f"/api/v1/jobs/{job_id}/frame?time_sec=0.5&annotated=true")
    assert r_frame.status_code == 200
    assert r_frame.headers["content-type"].startswith("image/png")
    assert r_frame.content[:4] == b"\x89PNG"

    r_video = client.get(f"/api/v1/jobs/{job_id}/video", headers={"Range": "bytes=0-1023"})
    assert r_video.status_code == 206
    assert r_video.headers["content-range"].startswith("bytes 0-1023/")

    r_render = client.post(
        f"/api/v1/jobs/{job_id}/render",
        json={"layout_mode": "auto", "fps": 12, "include_audio": False},
    )
    assert r_render.status_code == 200
    render_info = r_render.json()
    assert render_info["layout_mode"] == "landscape_bottom"
    assert (render_info["width"], render_info["height"]) == (1920, 1080)
    assert Path(render_info["output_path"]).exists()

    r_rendered_stream = client.get(
        f"/api/v1/jobs/{job_id}/rendered-video",
        headers={"Range": "bytes=0-511"},
    )
    assert r_rendered_stream.status_code == 206
