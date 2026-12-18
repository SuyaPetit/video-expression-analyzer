"""Pluggable Multimodal VLM emotion analyzer (OpenAI-compatible, Anthropic, Gemini)."""

from __future__ import annotations

import base64
import json
import math
import os
import re
from typing import Any, Literal, Optional, Sequence

import cv2
import httpx
import numpy as np

from vea.engine.emotion_local import LocalEmotionEstimator
from vea.models import (
    DEFAULT_EMOTIONS,
    EmotionSpec,
    FaceBox,
    TranscriptSegment,
    compute_top4,
    normalize_emotions,
)

VLMBackend = Literal["openai_compat", "anthropic", "gemini"]


def build_contact_strip(
    frames_with_times: Sequence[tuple[float, np.ndarray, Optional[FaceBox]]],
    cols: int = 2,
    tile_size: tuple[int, int] = (480, 270),
) -> bytes:
    """Create a 2x2 or 1x4 timestamped JPEG contact strip for multimodal VLM input."""
    if not frames_with_times:
        raise ValueError("frames_with_times must not be empty")

    tw, th = tile_size
    n = len(frames_with_times)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    canvas = np.full((rows * th, cols * tw, 3), (20, 22, 28), dtype=np.uint8)

    for idx, (t_sec, frame_bgr, face) in enumerate(frames_with_times):
        r = idx // cols
        c = idx % cols
        fh, fw = frame_bgr.shape[:2]

        # Build a side-by-side or full tile; if face exists, draw subtle box & add zoom inset
        tile = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        if face is not None:
            fx0 = max(0, int(face.x * fw))
            fy0 = max(0, int(face.y * fh))
            fx1 = min(fw, int((face.x + face.w) * fw))
            fy1 = min(fh, int((face.y + face.h) * fh))
            # Draw face indicator on tile
            tx0, ty0 = int(face.x * tw), int(face.y * th)
            tx1, ty1 = int((face.x + face.w) * tw), int((face.y + face.h) * th)
            cv2.rectangle(tile, (tx0, ty0), (tx1, ty1), (90, 197, 232), 2)
            # Inset zoomed face crop in top-right of tile for clear facial detail
            pad_x = max(8, int((fx1 - fx0) * 0.35))
            pad_y = max(8, int((fy1 - fy0) * 0.35))
            cx0, cy0 = max(0, fx0 - pad_x), max(0, fy0 - pad_y)
            cx1, cy1 = min(fw, fx1 + pad_x), min(fh, fy1 + pad_y)
            if cx1 - cx0 >= 12 and cy1 - cy0 >= 12:
                inset_size = max(72, int(th * 0.42))
                face_crop = cv2.resize(
                    frame_bgr[cy0:cy1, cx0:cx1],
                    (inset_size, inset_size),
                    interpolation=cv2.INTER_CUBIC,
                )
                ix0 = tw - inset_size - 8
                iy0 = 8
                tile[iy0 : iy0 + inset_size, ix0 : ix0 + inset_size] = face_crop
                cv2.rectangle(
                    tile,
                    (ix0, iy0),
                    (ix0 + inset_size, iy0 + inset_size),
                    (90, 197, 232),
                    2,
                )

        # Timestamp tag in top-left corner
        label = f"#{idx + 1} t={t_sec:.2f}s"
        cv2.rectangle(tile, (6, 6), (164, 34), (15, 17, 21), -1)
        cv2.putText(
            tile,
            label,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        y0 = r * th
        x0 = c * tw
        canvas[y0 : y0 + th, x0 : x0 + tw] = tile

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode VLM contact strip JPEG")
    return bytes(buf)


def build_vlm_prompt(
    times: Sequence[float],
    emotions: Sequence[EmotionSpec],
    transcript_window: Sequence[TranscriptSegment] = (),
    audio_summary: str = "",
) -> str:
    """Build strict JSON prompt asking VLM for per-frame 10-emotion weights summing to 100."""
    emotion_lines = ", ".join(
        f"{e.name}({e.description})" if e.description else e.name for e in emotions
    )
    time_list = ", ".join(f"#{i + 1}: {t:.2f}s" for i, t in enumerate(times))
    transcript_text = " | ".join(
        f"[{seg.start:.1f}-{seg.end:.1f}s] {seg.text}" for seg in transcript_window
    )
    parts = [
        "你是多模态视频微表情与情绪分析专家。请观察图片网格中按编号排列的视频帧（每帧右上角有放大的人脸区域），结合语音/字幕信息，为每一帧给出精确的10维情绪百分比分布。",
        f"帧时间戳: {time_list}",
        f"情绪维度（每帧所有情绪权重之和必须严格等于 100）: {emotion_lines}",
    ]
    if transcript_text:
        parts.append(f"该时间窗语音转写: {transcript_text}")
    if audio_summary:
        parts.append(f"声学能量特征: {audio_summary}")
    parts.append(
        "请只输出严格合法的 JSON（不要输出 Markdown 代码块或多余文字），格式如下：\n"
        '{"frames": [{"index": 1, "emotions": {"愤怒": 10, ...}, "note": "不超过16字的中文微表情提示"}]}'
    )
    return "\n".join(parts)


def build_vlm_payload(
    backend: VLMBackend,
    strip_b64: str,
    prompt: str,
    model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Construct (url, headers, json_body) for openai_compat, anthropic, or gemini."""
    if backend == "openai_compat":
        base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        key = api_key or os.environ.get("OPENAI_API_KEY") or "ollama"
        mdl = model or "gpt-4o-mini"
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": mdl,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{strip_b64}"},
                        },
                    ],
                }
            ],
        }
        return url, headers, body

    if backend == "anthropic":
        base = (api_base or "https://api.anthropic.com").rstrip("/")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY") or ""
        mdl = model or "claude-3-5-sonnet-latest"
        url = f"{base}/v1/messages" if not base.endswith("/v1") else f"{base}/messages"
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        body = {
            "model": mdl,
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": strip_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        return url, headers, body

    if backend == "gemini":
        base = (api_base or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        mdl = model or "gemini-2.0-flash"
        url = f"{base}/models/{mdl}:generateContent"
        if key:
            url = f"{url}?key={key}"
        headers = {"Content-Type": "application/json"}
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": strip_b64,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.2},
        }
        return url, headers, body

    raise ValueError(f"Unsupported VLM backend: {backend}")


def _extract_text_from_api_response(backend: VLMBackend, data: dict[str, Any]) -> str:
    if backend == "openai_compat":
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content", "")
            if isinstance(content, list):
                return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            return str(content)
    elif backend == "anthropic":
        content = data.get("content") or []
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    elif backend == "gemini":
        candidates = data.get("candidates") or []
        if candidates:
            parts = (candidates[0].get("content") or {}).get("parts") or []
            return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
    return ""


def parse_vlm_response(
    raw_text: str,
    emotions: Sequence[EmotionSpec] = DEFAULT_EMOTIONS,
    expected_count: int = 1,
) -> list[dict[str, Any]]:
    """Parse VLM JSON response into normalized per-frame emotion dicts."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Locate JSON object or array
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if not match:
        raise ValueError("No JSON object found in VLM response")

    parsed = json.loads(match.group(1))
    if isinstance(parsed, dict):
        items = parsed.get("frames") or parsed.get("results") or [parsed]
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Unexpected JSON structure from VLM")

    specs = list(emotions)
    results: list[dict[str, Any]] = []
    for item in items[:expected_count]:
        if not isinstance(item, dict):
            continue
        raw_emotions = item.get("emotions") if isinstance(item.get("emotions"), dict) else item
        norm = normalize_emotions(
            {str(k): float(v) for k, v in raw_emotions.items() if isinstance(v, (int, float))},
            specs,
        )
        note = str(item.get("note", "")).strip()[:40]
        results.append({"emotions": norm, "note": note})

    if not results:
        raise ValueError("Parsed 0 valid emotion entries from VLM response")

    while len(results) < expected_count:
        results.append(results[-1])
    return results


def analyze_frames_vlm(
    sampled_frames: Sequence[tuple[float, int, np.ndarray, Optional[FaceBox], float, float]],
    backend: VLMBackend,
    emotions: Optional[list[EmotionSpec]] = None,
    transcript: Sequence[TranscriptSegment] = (),
    model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    window_size: int = 4,
    progress_cb=None,
) -> list[tuple[dict[str, float], str, float, list[dict], str]]:
    """Run VLM emotion inference in 4-frame contact strips with clean local fallback."""
    specs = emotions or list(DEFAULT_EMOTIONS)
    fallback_est = LocalEmotionEstimator(emotions=specs)
    total = len(sampled_frames)
    if total == 0:
        return []

    raw_outputs: list[tuple[dict[str, float], str]] = []

    with httpx.Client(timeout=60.0) as client:
        for start_idx in range(0, total, window_size):
            chunk = sampled_frames[start_idx : start_idx + window_size]
            strip_inputs = [(t, frame, face) for (t, _, frame, face, _, _) in chunk]
            t_min = chunk[0][0]
            t_max = chunk[-1][0]
            t_win = [
                seg for seg in transcript if seg.end >= t_min - 0.5 and seg.start <= t_max + 0.5
            ]
            avg_rms = float(np.mean([c[4] for c in chunk]))
            avg_onset = float(np.mean([c[5] for c in chunk]))
            audio_note = f"平均音量强度={avg_rms:.2f}, 节奏突增={avg_onset:.2f}"

            parsed_chunk: Optional[list[dict[str, Any]]] = None
            try:
                strip_bytes = build_contact_strip(strip_inputs, cols=2)
                strip_b64 = base64.b64encode(strip_bytes).decode("ascii")
                prompt = build_vlm_prompt(
                    [c[0] for c in chunk], specs, t_win, audio_summary=audio_note
                )
                url, headers, body = build_vlm_payload(
                    backend=backend,
                    strip_b64=strip_b64,
                    prompt=prompt,
                    model=model,
                    api_base=api_base,
                    api_key=api_key,
                )
                # Skip HTTP call when no API key is available for cloud backends
                has_auth = bool(
                    api_key
                    or (backend == "openai_compat" and (api_base or os.environ.get("OPENAI_API_KEY")))
                    or (backend == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"))
                    or (backend == "gemini" and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")))
                )
                if has_auth:
                    resp = client.post(url, headers=headers, json=body)
                    if resp.status_code < 400:
                        raw_text = _extract_text_from_api_response(backend, resp.json())
                        parsed_chunk = parse_vlm_response(raw_text, specs, expected_count=len(chunk))
            except Exception:
                parsed_chunk = None

            if parsed_chunk is not None:
                for entry in parsed_chunk:
                    raw_outputs.append((entry["emotions"], entry["note"]))
            else:
                for _, _, frame, face, rms, onset in chunk:
                    em, dom, _, _, note = fallback_est.estimate_frame(frame, face, rms, onset)
                    raw_outputs.append((em, f"{note} (本地回退)"))

            if progress_cb:
                progress_cb(min(1.0, (start_idx + len(chunk)) / float(total)))

    # Temporal smoothing across VLM windows for smooth stacked area curves
    smoothed_results: list[tuple[dict[str, float], str, float, list[dict], str]] = []
    prev_em: Optional[dict[str, float]] = None
    for em, note in raw_outputs:
        if prev_em is not None:
            blended = {k: prev_em[k] * 0.35 + em[k] * 0.65 for k in em}
            em = normalize_emotions(blended, specs)
        prev_em = em
        dom = max(em.keys(), key=lambda k: em[k])
        dom_score = round(em[dom], 2)
        top4 = compute_top4(em, specs)
        smoothed_results.append((em, dom, dom_score, top4, note))

    return smoothed_results
