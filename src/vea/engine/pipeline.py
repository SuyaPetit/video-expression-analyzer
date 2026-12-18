"""End-to-end video analysis pipeline, emotion peak querying, and annotated frame extraction."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import av
import cv2
import numpy as np

from vea.engine.audio import extract_audio_features, sample_audio_at, transcribe_audio
from vea.engine.emotion_local import LocalEmotionEstimator
from vea.engine.emotion_vlm import analyze_frames_vlm
from vea.engine.face_tracker import FaceTracker
from vea.engine.renderer import draw_reticle_and_badge
from vea.models import (
    DEFAULT_EMOTIONS,
    AnalysisConfig,
    AnalysisResult,
    EmotionFrame,
    EmotionSpec,
    FaceBox,
    TranscriptSegment,
    normalize_emotions,
)
from vea.storage import create_job_id, save_job_status, save_result


def _emit_progress(
    cb: Optional[Callable[..., Any]],
    progress: float,
    stage: str,
    message: str,
) -> None:
    if cb is None:
        return
    try:
        cb(round(float(progress), 4), stage, message)
    except TypeError:
        try:
            cb(round(float(progress), 4))
        except Exception:
            pass
    except Exception:
        pass


def _probe_video_metadata(source_path: str) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_sec) using PyAV with OpenCV fallback."""
    try:
        container = av.open(source_path)
        try:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                raise RuntimeError("No video stream found")
            vs = v_streams[0]
            width = int(vs.codec_context.width)
            height = int(vs.codec_context.height)
            fps = float(vs.average_rate) if vs.average_rate else 30.0
            if container.duration is not None:
                duration_sec = float(container.duration) / float(av.time_base)
            elif vs.duration is not None and vs.time_base is not None:
                duration_sec = float(vs.duration * vs.time_base)
            else:
                duration_sec = 0.0
            if duration_sec > 0.0 and width > 0 and height > 0:
                return width, height, fps, duration_sec
        finally:
            container.close()
    except Exception:
        pass

    cap = cv2.VideoCapture(source_path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        n_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0.0
        duration_sec = n_frames / fps if fps > 0 else 0.0
        return width, height, fps, duration_sec
    finally:
        cap.release()


def _sample_video_frames(
    source_path: str,
    start_sec: float,
    end_sec: float,
    sample_fps: float,
    progress_cb: Optional[Callable[..., Any]] = None,
) -> list[tuple[float, int, np.ndarray]]:
    """Decode and sample frames at target timestamps over [start_sec, end_sec]."""
    step = 1.0 / max(0.2, float(sample_fps))
    targets: list[float] = []
    t = start_sec
    while t <= end_sec + 1e-4:
        targets.append(round(t, 4))
        t += step
    if not targets:
        targets = [round(start_sec, 4)]

    sampled: list[tuple[float, int, np.ndarray]] = []
    try:
        container = av.open(source_path)
        try:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return []
            vs = v_streams[0]
            vs.thread_type = "AUTO"
            if start_sec > 0.25:
                container.seek(int(max(0.0, start_sec - 0.5) * av.time_base))

            target_idx = 0
            last_img: Optional[np.ndarray] = None
            last_t: float = start_sec
            frame_idx = 0
            for frame in container.decode(vs):
                ft = float(frame.time) if frame.time is not None else (frame_idx / float(vs.average_rate or 30.0))
                frame_idx += 1
                if ft + 0.25 < start_sec:
                    continue

                if ft >= targets[target_idx] - 0.02:
                    bgr = frame.to_ndarray(format="bgr24")
                    while target_idx < len(targets) and ft >= targets[target_idx] - 0.02:
                        sampled.append((targets[target_idx], frame_idx - 1, bgr))
                        target_idx += 1
                        if progress_cb and len(targets) > 0:
                            _emit_progress(
                                progress_cb,
                                0.15 + 0.30 * (target_idx / float(len(targets))),
                                "sampling",
                                f"正在采样视频帧 {target_idx}/{len(targets)}",
                            )
                    last_img = bgr
                    last_t = ft
                else:
                    last_t = ft

                if target_idx >= len(targets) or ft > end_sec + 0.5:
                    break

            # Fill trailing target timestamps if video ended slightly early
            if last_img is not None:
                while target_idx < len(targets):
                    sampled.append((targets[target_idx], max(0, frame_idx - 1), last_img))
                    target_idx += 1
            return sampled
        finally:
            container.close()
    except Exception:
        # OpenCV VideoCapture fallback
        cap = cv2.VideoCapture(source_path)
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            for idx, tgt in enumerate(targets):
                f_no = max(0, int(round(tgt * fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_no)
                ok, frame = cap.read()
                if ok and frame is not None:
                    sampled.append((tgt, f_no, frame))
                if progress_cb:
                    _emit_progress(
                        progress_cb,
                        0.15 + 0.30 * ((idx + 1) / float(len(targets))),
                        "sampling",
                        f"正在采样视频帧 {idx + 1}/{len(targets)}",
                    )
            return sampled
        finally:
            cap.release()


def summarize_video_emotions(result: AnalysisResult) -> dict[str, Any]:
    """Build aggregate emotion statistics and top moments for an AnalysisResult."""
    frames = result.frames
    emotions = result.emotions or list(DEFAULT_EMOTIONS)
    if not frames:
        return {
            "frame_count": 0,
            "duration_sec": result.duration_sec,
            "dominant_emotion": emotions[0].name if emotions else "",
            "average_emotions": {},
            "dominant_distribution": {},
            "face_detected_ratio": 0.0,
            "top_moments": [],
        }

    avg_raw: dict[str, float] = {}
    for spec in emotions:
        avg_raw[spec.name] = float(np.mean([f.emotions.get(spec.name, 0.0) for f in frames]))
    average_emotions = normalize_emotions(avg_raw, emotions)

    dom_counts = Counter(f.dominant_emotion for f in frames)
    dominant_emotion = max(average_emotions.keys(), key=lambda k: average_emotions[k])
    face_ratio = sum(1 for f in frames if f.face is not None) / float(len(frames))

    t_start = float(result.summary.get("analyzed_start_sec", frames[0].time_sec))
    t_end = float(result.summary.get("analyzed_end_sec", frames[-1].time_sec))
    peaks = query_emotion_peaks(result, emotion=None, top_k=3)

    return {
        "frame_count": len(frames),
        "duration_sec": round(result.duration_sec, 3),
        "analyzed_start_sec": round(t_start, 3),
        "analyzed_end_sec": round(t_end, 3),
        "dominant_emotion": dominant_emotion,
        "average_emotions": average_emotions,
        "dominant_distribution": dict(dom_counts),
        "face_detected_ratio": round(face_ratio, 4),
        "top_moments": peaks,
    }


def query_emotion_peaks(
    result: AnalysisResult,
    emotion: Optional[str] = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top-K peak timestamp moments (overall or for a specific emotion)."""
    frames = result.frames
    if not frames or top_k <= 0:
        return []

    def score_of(f: EmotionFrame) -> float:
        if emotion:
            return float(f.emotions.get(emotion, 0.0))
        return float(f.dominant_score)

    ordered = sorted(frames, key=score_of, reverse=True)
    selected: list[EmotionFrame] = []
    min_gap = 1.5

    for f in ordered:
        if all(abs(f.time_sec - s.time_sec) >= min_gap for s in selected):
            selected.append(f)
        if len(selected) >= top_k:
            break

    if len(selected) < min(top_k, len(ordered)):
        seen_times = {s.time_sec for s in selected}
        for f in ordered:
            if f.time_sec not in seen_times:
                selected.append(f)
                seen_times.add(f.time_sec)
            if len(selected) >= top_k:
                break

    out: list[dict[str, Any]] = []
    for f in selected:
        out.append(
            {
                "time_sec": f.time_sec,
                "frame_index": f.frame_index,
                "emotion": emotion or f.dominant_emotion,
                "score": round(score_of(f), 2),
                "dominant_emotion": f.dominant_emotion,
                "dominant_score": f.dominant_score,
                "top4": f.top4,
                "note": f.note,
                "face": f.face.model_dump() if f.face else None,
            }
        )
    return out


def _read_single_frame(source_path: str, time_sec: float) -> np.ndarray:
    """Read a single BGR frame near time_sec using PyAV with OpenCV fallback."""
    try:
        container = av.open(source_path)
        try:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                raise RuntimeError("No video stream")
            vs = v_streams[0]
            if time_sec > 0.25:
                container.seek(int(max(0.0, time_sec - 0.5) * av.time_base))
            best_frame = None
            best_dt = 1e9
            for frame in container.decode(vs):
                ft = float(frame.time) if frame.time is not None else 0.0
                dt = abs(ft - time_sec)
                if dt < best_dt:
                    best_dt = dt
                    best_frame = frame
                if ft >= time_sec + 0.02 and best_frame is not None:
                    break
            if best_frame is not None:
                return best_frame.to_ndarray(format="bgr24")
        finally:
            container.close()
    except Exception:
        pass

    cap = cv2.VideoCapture(source_path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
    finally:
        cap.release()
    raise RuntimeError(f"Could not read frame at {time_sec}s from {source_path}")


def extract_expression_frame(
    result: AnalysisResult,
    time_sec: float,
    annotated: bool = True,
) -> bytes:
    """Extract a video frame near time_sec as PNG bytes, optionally with reticle + badge overlay."""
    bgr = _read_single_frame(result.source_path, time_sec)
    if annotated and result.frames:
        nearest = min(result.frames, key=lambda f: abs(f.time_sec - time_sec))
        emotions = result.emotions or list(DEFAULT_EMOTIONS)
        color_map = {e.name: e.color for e in emotions}
        dom_color = color_map.get(nearest.dominant_emotion, "#4CC7AA")
        fh, fw = bgr.shape[:2]
        if nearest.face is not None:
            cx_px = nearest.face.cx * fw
            cy_px = nearest.face.cy * fh
            r_px = nearest.face.radius * min(fw, fh)
        else:
            cx_px, cy_px, r_px = None, None, None
        bgr = draw_reticle_and_badge(
            bgr,
            cx_px,
            cy_px,
            r_px,
            nearest.dominant_emotion,
            nearest.dominant_score,
            dom_color,
        )

    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode extracted frame to PNG")
    return bytes(buf)


def analyze_video(
    config: AnalysisConfig,
    progress_cb: Optional[Callable[..., Any]] = None,
    job_id: Optional[str] = None,
) -> AnalysisResult:
    """Run full face tracking, audio feature extraction, emotion analysis, and save results."""
    src = Path(config.source_path)
    if not src.exists():
        raise FileNotFoundError(f"Source video not found: {config.source_path}")

    jid = job_id or create_job_id()
    save_job_status(
        jid,
        status="running",
        progress=0.02,
        stage="init",
        message="正在读取视频元数据",
        source_path=str(src),
    )
    _emit_progress(progress_cb, 0.02, "init", "正在读取视频元数据")

    try:
        width, height, native_fps, duration_sec = _probe_video_metadata(str(src))
        start_sec = max(0.0, float(config.start_sec or 0.0))
        end_sec = (
            min(duration_sec, float(config.end_sec))
            if config.end_sec is not None and duration_sec > 0
            else (float(config.end_sec) if config.end_sec is not None else duration_sec)
        )
        if end_sec <= start_sec:
            end_sec = max(start_sec + 1.0, duration_sec)

        emotions: list[EmotionSpec] = list(config.emotions) if config.emotions else list(DEFAULT_EMOTIONS)

        # 1. Audio features & optional ASR
        _emit_progress(progress_cb, 0.08, "audio", "正在提取音轨能量特征")
        audio_feat = extract_audio_features(str(src), start_sec=start_sec, end_sec=end_sec)
        transcript: list[TranscriptSegment] = []
        if config.enable_asr:
            _emit_progress(progress_cb, 0.12, "asr", "正在进行语音转写")
            transcript = transcribe_audio(
                str(src),
                start_sec=start_sec,
                end_sec=end_sec,
                api_key=config.api_key,
                api_base=config.api_base,
            )

        # 2. Sample video frames
        _emit_progress(progress_cb, 0.15, "sampling", "正在采样视频帧")
        sampled_raw = _sample_video_frames(
            str(src), start_sec, end_sec, config.sample_fps, progress_cb=progress_cb
        )
        if not sampled_raw:
            raise RuntimeError(f"No frames could be decoded from {src}")

        # 3. Face tracking
        tracker = FaceTracker()
        tracked_samples: list[tuple[float, int, np.ndarray, Optional[FaceBox], float, float]] = []
        n_samples = len(sampled_raw)
        for idx, (t_sec, f_idx, bgr) in enumerate(sampled_raw):
            face = tracker.track_frame(bgr, time_sec=t_sec)
            rms, onset = sample_audio_at(audio_feat, t_sec)
            tracked_samples.append((t_sec, f_idx, bgr, face, rms, onset))
            if idx % max(1, n_samples // 10) == 0 or idx == n_samples - 1:
                _emit_progress(
                    progress_cb,
                    0.45 + 0.25 * ((idx + 1) / float(n_samples)),
                    "tracking",
                    f"正在追踪人脸与微表情 {idx + 1}/{n_samples}",
                )

        # 4. Emotion inference (local CPU vs VLM)
        emotion_frames: list[EmotionFrame] = []
        if config.backend == "local":
            estimator = LocalEmotionEstimator(emotions=emotions)
            for idx, (t_sec, f_idx, bgr, face, rms, onset) in enumerate(tracked_samples):
                em, dom, dom_score, top4, note = estimator.estimate_frame(bgr, face, rms, onset)
                emotion_frames.append(
                    EmotionFrame(
                        time_sec=round(t_sec, 3),
                        frame_index=f_idx,
                        face=face,
                        emotions=em,
                        dominant_emotion=dom,
                        dominant_score=dom_score,
                        top4=top4,
                        note=note,
                    )
                )
                if idx % max(1, n_samples // 8) == 0 or idx == n_samples - 1:
                    _emit_progress(
                        progress_cb,
                        0.70 + 0.25 * ((idx + 1) / float(n_samples)),
                        "emotion",
                        f"正在计算多维情绪分布 {idx + 1}/{n_samples}",
                    )
        else:
            def _vlm_prog(frac: float) -> None:
                _emit_progress(
                    progress_cb,
                    0.70 + 0.25 * frac,
                    "emotion_vlm",
                    f"正在调用 {config.backend} VLM 分析情绪 ({int(frac * 100)}%)",
                )

            vlm_outputs = analyze_frames_vlm(
                tracked_samples,
                backend=config.backend,
                emotions=emotions,
                transcript=transcript,
                model=config.model,
                api_base=config.api_base,
                api_key=config.api_key,
                progress_cb=_vlm_prog,
            )
            for (t_sec, f_idx, _, face, _, _), (em, dom, dom_score, top4, note) in zip(
                tracked_samples, vlm_outputs
            ):
                emotion_frames.append(
                    EmotionFrame(
                        time_sec=round(t_sec, 3),
                        frame_index=f_idx,
                        face=face,
                        emotions=em,
                        dominant_emotion=dom,
                        dominant_score=dom_score,
                        top4=top4,
                        note=note,
                    )
                )

        result = AnalysisResult(
            job_id=jid,
            source_path=str(src),
            duration_sec=round(duration_sec if duration_sec > 0 else end_sec, 3),
            fps=round(native_fps, 3),
            width=width,
            height=height,
            backend=config.backend,
            emotions=emotions,
            frames=emotion_frames,
            transcript=transcript,
            summary={
                "analyzed_start_sec": round(start_sec, 3),
                "analyzed_end_sec": round(end_sec, 3),
            },
        )
        result.summary = summarize_video_emotions(result)

        save_result(result)
        save_job_status(
            jid,
            status="completed",
            progress=1.0,
            stage="completed",
            message=f"分析完成：{len(emotion_frames)} 帧，主导情绪 {result.summary.get('dominant_emotion', '')}",
            source_path=str(src),
            created_at=result.created_at,
        )
        _emit_progress(progress_cb, 1.0, "completed", "分析完成")
        return result
    except Exception as exc:
        save_job_status(
            jid,
            status="failed",
            progress=0.0,
            stage="failed",
            message=str(exc),
            source_path=str(src),
        )
        raise
