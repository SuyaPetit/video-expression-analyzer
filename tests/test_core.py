"""Unit tests for core models, normalization, face tracker, and VLM client."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from vea.engine import emotion_vlm
from vea.engine.face_tracker import FaceTracker
from vea.models import (
    DEFAULT_EMOTIONS,
    FaceBox,
    RenderConfig,
    TranscriptSegment,
    compute_top4,
    normalize_emotions,
    resolve_render_layout,
)

SAMPLE_VIDEO = Path(r"C:\Users\T1825\Downloads\让 GPT 6.3 看电棍 - 1080P 高清 - 30fps - H.264.mp4")


def test_default_emotions_and_colors() -> None:
    expected = [
        ("愤怒", "#F25757"),
        ("急躁", "#F79D45"),
        ("激动", "#F8D056"),
        ("疑惑", "#8A8CF2"),
        ("戏谑", "#B48CE8"),
        ("苦笑", "#E87BB5"),
        ("专注", "#4CC7AA"),
        ("平静", "#78D895"),
        ("认真", "#53BEE8"),
        ("无奈", "#8AC4F2"),
    ]
    assert len(DEFAULT_EMOTIONS) == 10
    assert [(e.name, e.color) for e in DEFAULT_EMOTIONS] == expected


@pytest.mark.parametrize(
    "raw",
    [
        {"愤怒": 66, "激动": 17, "急躁": 11, "疑惑": 6},
        {"愤怒": 0, "平静": 0},
        {},
        {"专注": -5, "认真": 12.345, "平静": 7.777, "无奈": 3.333},
        {e.name: float(i + 1) for i, e in enumerate(DEFAULT_EMOTIONS)},
    ],
)
def test_normalize_emotions_and_top4_sums(raw: dict[str, float]) -> None:
    norm = normalize_emotions(raw)
    assert len(norm) == 10
    assert set(norm.keys()) == {e.name for e in DEFAULT_EMOTIONS}
    assert all(v >= 0.0 for v in norm.values())
    assert pytest.approx(sum(norm.values()), abs=1e-6) == 100.0

    top4 = compute_top4(norm)
    assert len(top4) == 4
    assert all(isinstance(item["score"], int) and item["score"] >= 0 for item in top4)
    assert sum(item["score"] for item in top4) == 100


def test_resolve_render_layout_adaptive_and_explicit() -> None:
    mode_land, w_land, h_land = resolve_render_layout(RenderConfig(layout_mode="auto"), 1920, 1080)
    assert (mode_land, w_land, h_land) == ("landscape_bottom", 1920, 1080)

    mode_port, w_port, h_port = resolve_render_layout(RenderConfig(layout_mode="auto"), 884, 1920)
    assert (mode_port, w_port, h_port) == ("portrait_side", 1920, 1080)

    mode_3p, w_3p, h_3p = resolve_render_layout(RenderConfig(layout_mode="vertical_3panel"), 884, 1920)
    assert (mode_3p, w_3p, h_3p) == ("vertical_3panel", 884, 1920)

    mode_pb, w_pb, h_pb = resolve_render_layout(RenderConfig(layout_mode="portrait_bottom"), 884, 1920)
    assert (mode_pb, w_pb, h_pb) == ("portrait_bottom", 1080, 1920)


def _make_synthetic_face_like_frame(width: int = 640, height: int = 480) -> np.ndarray:
    frame = np.full((height, width, 3), (24, 26, 32), dtype=np.uint8)
    # Head oval, eyes, brows, nose, mouth
    cv2.ellipse(frame, (320, 220), (75, 95), 0, 0, 360, (165, 195, 225), -1)
    cv2.circle(frame, (290, 195), 10, (40, 40, 45), -1)
    cv2.circle(frame, (350, 195), 10, (40, 40, 45), -1)
    cv2.line(frame, (275, 175), (305, 175), (50, 40, 35), 4)
    cv2.line(frame, (335, 175), (365, 175), (50, 40, 35), 4)
    cv2.ellipse(frame, (320, 255), (28, 12), 0, 0, 180, (70, 75, 140), 3)
    return frame


def test_face_tracker_synthetic_smoothing_and_occlusion_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = FaceTracker(ema_alpha=0.5, max_hold_sec=1.0)
    synthetic = _make_synthetic_face_like_frame()
    # Ensure synthetic frame does not crash real YuNet detector
    _ = tracker.track_frame(synthetic, time_sec=0.0)

    # Verify EMA smoothing + occlusion hold deterministically
    tracker.reset()
    box_a = FaceBox(x=0.2, y=0.2, w=0.2, h=0.2, cx=0.3, cy=0.3, radius=0.12, confidence=0.95)
    box_b = FaceBox(x=0.24, y=0.2, w=0.2, h=0.2, cx=0.34, cy=0.3, radius=0.12, confidence=0.92)
    seq = iter([[box_a], [box_b], []])

    monkeypatch.setattr(tracker, "_detect_near_last", lambda frame, last: None)
    monkeypatch.setattr(tracker, "_detect_in_image", lambda frame, max_dim=960: next(seq, []))

    f1 = tracker.track_frame(synthetic, time_sec=0.0)
    assert f1 is not None and pytest.approx(f1.cx, abs=1e-4) == 0.3

    f2 = tracker.track_frame(synthetic, time_sec=0.5)
    assert f2 is not None and pytest.approx(f2.cx, abs=1e-4) == 0.32  # 0.5 EMA between 0.30 and 0.34

    f3 = tracker.track_frame(synthetic, time_sec=1.0)  # Held within max_hold_sec=1.0 (dt=0.5)
    assert f3 is not None and f3.confidence < f2.confidence

    f4 = tracker.track_frame(synthetic, time_sec=2.5)  # Expired (> 1.0s)
    assert f4 is None


def test_face_tracker_on_real_video_frames() -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip(f"Sample video not found: {SAMPLE_VIDEO}")

    tracker = FaceTracker()
    detected = 0
    checked = 0
    container = av.open(str(SAMPLE_VIDEO))
    try:
        v_stream = next(s for s in container.streams if s.type == "video")
        for idx, frame in enumerate(container.decode(v_stream)):
            if idx % 15 != 0:
                continue
            bgr = frame.to_ndarray(format="bgr24")
            box = tracker.track_frame(bgr, time_sec=idx / 30.0)
            checked += 1
            if box is not None:
                detected += 1
                assert 0.0 <= box.cx <= 1.0
                assert 0.0 <= box.cy <= 1.0
                assert 0.01 <= box.radius <= 0.5
            if checked >= 6:
                break
    finally:
        container.close()

    assert checked >= 5
    assert detected >= 3


@pytest.mark.parametrize("backend", ["openai_compat", "anthropic", "gemini"])
def test_vlm_payload_builder_and_parser(backend: str) -> None:
    prompt = emotion_vlm.build_vlm_prompt(
        times=[0.0, 0.5],
        emotions=DEFAULT_EMOTIONS,
        transcript_window=[TranscriptSegment(start=0.0, end=1.0, text="测试语音")],
        audio_summary="平均音量强度=0.50",
    )
    assert "测试语音" in prompt

    url, headers, body = emotion_vlm.build_vlm_payload(
        backend=backend,  # type: ignore[arg-type]
        strip_b64="ZmFrZQ==",
        prompt=prompt,
        model="test-model",
        api_base="https://example.invalid/v1" if backend == "openai_compat" else None,
        api_key="secret-key",
    )
    if backend == "openai_compat":
        assert url == "https://example.invalid/v1/chat/completions"
        assert headers["Authorization"] == "Bearer secret-key"
        assert body["model"] == "test-model"
        assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    elif backend == "anthropic":
        assert url.endswith("/v1/messages")
        assert headers["x-api-key"] == "secret-key"
        assert body["messages"][0]["content"][0]["source"]["data"] == "ZmFrZQ=="
    else:
        assert "test-model:generateContent" in url
        assert "key=secret-key" in url
        assert body["contents"][0]["parts"][1]["inline_data"]["data"] == "ZmFrZQ=="


def test_parse_vlm_response_fenced_and_normalization() -> None:
    fenced = """```json
    {
      "frames": [
        {
          "index": 1,
          "emotions": {"愤怒": 60, "急躁": 20, "激动": 20},
          "note": "情绪激动皱眉"
        }
      ]
    }
    ```"""
    parsed = emotion_vlm.parse_vlm_response(fenced, DEFAULT_EMOTIONS, expected_count=2)
    assert len(parsed) == 2
    assert parsed[0]["note"] == "情绪激动皱眉"
    assert pytest.approx(sum(parsed[0]["emotions"].values()), abs=1e-6) == 100.0
    assert parsed[0]["emotions"]["愤怒"] == 60.0


@pytest.mark.parametrize("backend", ["openai_compat", "anthropic", "gemini"])
def test_analyze_frames_vlm_mocked_http(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    fake_frame = _make_synthetic_face_like_frame(320, 180)
    sampled = [
        (0.0, 0, fake_frame, None, 0.3, 0.1),
        (0.5, 15, fake_frame, None, 0.6, 0.2),
    ]

    vlm_json = json.dumps(
        {
            "frames": [
                {"index": 1, "emotions": {"专注": 70, "认真": 30}, "note": "专注注视"},
                {"index": 2, "emotions": {"愤怒": 50, "急躁": 30, "激动": 20}, "note": "语速加快"},
            ]
        },
        ensure_ascii=False,
    )

    if backend == "openai_compat":
        api_resp = {"choices": [{"message": {"content": vlm_json}}]}
    elif backend == "anthropic":
        api_resp = {"content": [{"type": "text", "text": vlm_json}]}
    else:
        api_resp = {"candidates": [{"content": {"parts": [{"text": vlm_json}]}}]}

    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            return SimpleNamespace(status_code=200, json=lambda: api_resp)

    monkeypatch.setattr(emotion_vlm.httpx, "Client", DummyClient)

    results = emotion_vlm.analyze_frames_vlm(
        sampled,
        backend=backend,  # type: ignore[arg-type]
        api_key="dummy-key",
    )
    assert len(results) == 2
    for em, dom, dom_score, top4, note in results:
        assert pytest.approx(sum(em.values()), abs=1e-6) == 100.0
        assert sum(item["score"] for item in top4) == 100
        assert dom in em
        assert dom_score > 0
        assert isinstance(note, str) and len(note) > 0
