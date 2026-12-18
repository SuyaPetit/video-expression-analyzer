"""End-to-end tests on real video clip and adaptive portrait/landscape rendering."""

from __future__ import annotations

import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from vea.engine.pipeline import analyze_video
from vea.engine.renderer import render_annotated_video
from vea.models import AnalysisConfig, RenderConfig
from vea.storage import get_job_dir

SAMPLE_VIDEO = Path(r"C:\Users\T1825\Downloads\让 GPT 6.3 看电棍 - 1080P 高清 - 30fps - H.264.mp4")


def _inspect_mp4_streams(mp4_path: Path) -> tuple[int, int, str, bool]:
    """Return (width, height, video_codec_name, has_audio) via PyAV."""
    container = av.open(str(mp4_path))
    try:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        assert len(v_streams) >= 1, f"No video stream in {mp4_path}"
        vs = v_streams[0]
        return int(vs.codec_context.width), int(vs.codec_context.height), vs.codec_context.name, len(a_streams) >= 1
    finally:
        container.close()


def _build_landscape_clip_from_sample(dest_mp4: Path, duration_sec: float = 2.5, fps: int = 15) -> Path:
    """Create a 1280x720 landscape MP4 with a real speaker face region + AAC audio."""
    # Grab a frame from the real video's top facecam or middle panel to preserve a genuine face
    src_container = av.open(str(SAMPLE_VIDEO))
    try:
        vs = next(s for s in src_container.streams if s.type == "video")
        first_frame = next(src_container.decode(vs)).to_ndarray(format="bgr24")
    finally:
        src_container.close()

    sh, sw = first_frame.shape[:2]
    # Top panel in the sample 884x1920 video contains the zoomed speaker face
    face_patch = cv2.resize(first_frame[: int(sh * 0.34), :], (400, 360), interpolation=cv2.INTER_AREA)

    width, height = 1280, 720
    out = av.open(str(dest_mp4), mode="w")
    v_stream = out.add_stream("libx264", rate=fps)
    v_stream.width = width
    v_stream.height = height
    v_stream.pix_fmt = "yuv420p"

    a_stream = out.add_stream("aac", rate=44100)
    a_stream.layout = "mono"

    total_frames = int(round(duration_sec * fps))
    for i in range(total_frames):
        canvas = np.full((height, width, 3), (26, 30, 38), dtype=np.uint8)
        # Put simulated game/presentation area on left and facecam PIP in bottom-right
        cv2.rectangle(canvas, (40, 40), (820, 680), (42, 52, 68), -1)
        cv2.putText(canvas, f"Landscape Demo t={i / fps:.2f}s", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (220, 225, 235), 2)
        px = 860 + int(10 * math.sin(i * 0.3))
        py = 330
        canvas[py : py + 360, px : px + 400] = face_patch
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for pkt in v_stream.encode(vframe):
            out.mux(pkt)

    # Mux matching mono sine-wave audio frames (1024 samples per AAC frame)
    total_samples = int(duration_sec * 44100)
    sample_idx = 0
    while sample_idx < total_samples:
        n = min(1024, total_samples - sample_idx)
        t_arr = (np.arange(n) + sample_idx) / 44100.0
        pcm = (0.15 * np.sin(2.0 * math.pi * 220.0 * t_arr)).astype(np.float32)[None, :]
        aframe = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="mono")
        aframe.sample_rate = 44100
        aframe.pts = sample_idx
        for pkt in a_stream.encode(aframe):
            out.mux(pkt)
        sample_idx += n

    for pkt in v_stream.encode():
        out.mux(pkt)
    for pkt in a_stream.encode():
        out.mux(pkt)
    out.close()
    return dest_mp4


def test_e2e_real_portrait_clip_and_adaptive_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip(f"Sample video not found: {SAMPLE_VIDEO}")

    monkeypatch.setenv("VEA_DATA_DIR", str(tmp_path / "data"))

    # 1. Real 6-second clip analysis
    config = AnalysisConfig(
        source_path=str(SAMPLE_VIDEO),
        backend="local",
        sample_fps=2.0,
        start_sec=0.0,
        end_sec=6.0,
        enable_asr=False,
    )
    result = analyze_video(config)

    result_json = get_job_dir(result.job_id) / "result.json"
    assert result_json.exists()
    raw_doc = json.loads(result_json.read_text(encoding="utf-8"))
    assert len(raw_doc["frames"]) >= 10
    assert result.width == 884 and result.height == 1920

    face_hits = sum(1 for f in result.frames if f.face is not None)
    assert face_hits >= len(result.frames) * 0.5

    for frame in result.frames:
        assert len(frame.emotions) == 10
        assert pytest.approx(sum(frame.emotions.values()), abs=1e-6) == 100.0
        assert len(frame.top4) == 4
        assert sum(item["score"] for item in frame.top4) == 100

    # 2. Portrait auto render -> portrait_side (1920x1080) with H.264 + audio
    out_auto = Path(
        render_annotated_video(
            result,
            RenderConfig(
                layout_mode="auto",
                fps=15,
                include_audio=True,
                output_path=str(tmp_path / "portrait_auto.mp4"),
            ),
        )
    )
    assert out_auto.exists() and out_auto.stat().st_size > 10_000
    w, h, codec, has_audio = _inspect_mp4_streams(out_auto)
    assert (w, h) == (1920, 1080)
    assert codec == "h264"
    assert has_audio is True

    # 3. Explicit vertical_3panel render -> 884x1920 with H.264 + audio
    out_3p = Path(
        render_annotated_video(
            result,
            RenderConfig(
                layout_mode="vertical_3panel",
                fps=15,
                include_audio=True,
                output_path=str(tmp_path / "vertical_3panel.mp4"),
            ),
        )
    )
    assert out_3p.exists() and out_3p.stat().st_size > 10_000
    w3, h3, codec3, has_audio3 = _inspect_mp4_streams(out_3p)
    assert (w3, h3) == (884, 1920)
    assert codec3 == "h264"
    assert has_audio3 is True


def test_e2e_landscape_auto_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip(f"Sample video not found: {SAMPLE_VIDEO}")

    monkeypatch.setenv("VEA_DATA_DIR", str(tmp_path / "data"))

    landscape_src = _build_landscape_clip_from_sample(tmp_path / "landscape_src.mp4")
    result = analyze_video(
        AnalysisConfig(
            source_path=str(landscape_src),
            backend="local",
            sample_fps=2.0,
            enable_asr=False,
        )
    )
    assert result.width == 1280 and result.height == 720
    assert len(result.frames) >= 4

    out_land = Path(
        render_annotated_video(
            result,
            RenderConfig(
                layout_mode="auto",
                fps=15,
                include_audio=True,
                output_path=str(tmp_path / "landscape_auto.mp4"),
            ),
        )
    )
    assert out_land.exists() and out_land.stat().st_size > 10_000
    wl, hl, codecl, has_audiol = _inspect_mp4_streams(out_land)
    assert (wl, hl) == (1920, 1080)
    assert codecl == "h264"
    assert has_audiol is True
