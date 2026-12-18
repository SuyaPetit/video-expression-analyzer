"""Adaptive 3-panel / landscape / portrait video renderer with gold reticle & growing stacked area chart."""

from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import av
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vea.models import (
    DEFAULT_EMOTIONS,
    AnalysisResult,
    EmotionFrame,
    EmotionSpec,
    FaceBox,
    RenderConfig,
    compute_top4,
    normalize_emotions,
    resolve_render_layout,
)
from vea.storage import get_job_dir, load_job_status, save_job_status

BG_DARK = (21, 17, 15)        # #0F1115 in BGR
CARD_DARK = (28, 23, 22)      # #16171C in BGR
BADGE_BG = (42, 34, 30)       # #1E222A in BGR
GOLD_BGR = (90, 197, 232)     # #E8C55A in BGR
GOLD_RGB = (232, 197, 90)
WHITE_BGR = (245, 245, 245)
MUTED_RGB = (155, 163, 178)
GRID_BGR = (52, 47, 45)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (138, 196, 242)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    r, g, b = _hex_to_rgb(hex_color)
    return (b, g, r)


@lru_cache(maxsize=16)
def _load_cjk_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Dengb.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Deng.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fit_into_box(
    src_bgr: np.ndarray,
    box_w: int,
    box_h: int,
    bg_bgr: tuple[int, int, int] = BG_DARK,
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Resize src_bgr preserving aspect ratio inside (box_w, box_h) canvas."""
    sh, sw = src_bgr.shape[:2]
    scale = min(box_w / float(max(1, sw)), box_h / float(max(1, sh)))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = cv2.resize(src_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((box_h, box_w, 3), bg_bgr, dtype=np.uint8)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, scale, ox, oy, nw, nh


def _crop_facecam_panel(
    src_bgr: np.ndarray,
    face: Optional[FaceBox],
    panel_w: int,
    panel_h: int,
) -> tuple[np.ndarray, Optional[tuple[float, float, float]]]:
    """Crop & zoom onto the speaker facecam and map reticle (cx, cy, r) to panel coords."""
    sh, sw = src_bgr.shape[:2]
    if face is None:
        # Center crop fallback preserving panel aspect
        target_ar = panel_w / float(max(1, panel_h))
        src_ar = sw / float(max(1, sh))
        if src_ar > target_ar:
            ch = sh
            cw = int(round(ch * target_ar))
        else:
            cw = sw
            ch = int(round(cw / target_ar))
        x0 = max(0, (sw - cw) // 2)
        y0 = max(0, (sh - ch) // 2)
        crop = src_bgr[y0 : y0 + ch, x0 : x0 + cw]
        panel = cv2.resize(crop, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
        return panel, None

    min_dim = float(min(sw, sh))
    fcx = face.cx * sw
    fcy = face.cy * sh
    fr = max(24.0, face.radius * min_dim)

    # Zoom so the reticle diameter takes ~36-42% of the panel's shorter side
    target_ar = panel_w / float(max(1, panel_h))
    desired_half_h = max(fr * 2.55, min_dim * 0.14)
    half_h = min(sh * 0.5, desired_half_h)
    half_w = half_h * target_ar
    if half_w > sw * 0.5:
        half_w = sw * 0.5
        half_h = half_w / target_ar

    x0 = int(round(fcx - half_w))
    y0 = int(round(fcy - half_h))
    x1 = int(round(fcx + half_w))
    y1 = int(round(fcy + half_h))

    if x0 < 0:
        x1 = min(sw, x1 - x0)
        x0 = 0
    if y0 < 0:
        y1 = min(sh, y1 - y0)
        y0 = 0
    if x1 > sw:
        x0 = max(0, x0 - (x1 - sw))
        x1 = sw
    if y1 > sh:
        y0 = max(0, y0 - (y1 - sh))
        y1 = sh

    cw = max(16, x1 - x0)
    ch = max(16, y1 - y0)
    crop = src_bgr[y0:y1, x0:x1]
    panel = cv2.resize(crop, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)

    sx = panel_w / float(cw)
    sy = panel_h / float(ch)
    px = (fcx - x0) * sx
    py = (fcy - y0) * sy
    pr = fr * min(sx, sy)
    return panel, (px, py, pr)


def draw_reticle_and_badge(
    img_bgr: np.ndarray,
    cx_px: Optional[float],
    cy_px: Optional[float],
    radius_px: Optional[float],
    dominant_emotion: str,
    dominant_score: float,
    emotion_color_hex: str,
) -> np.ndarray:
    """Draw BV1ADm2zrEPC gold circular reticle, 4 cardinal ticks, arrow, and dark badge."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    scale = max(0.75, min(w, h) / 600.0)
    line_w = max(2, int(round(3 * scale)))

    pct_val = int(round(dominant_score))
    label_name = dominant_emotion
    label_pct = f"{pct_val}%"

    font_size = max(20, int(round(28 * scale)))
    font = _load_cjk_font(font_size, bold=True)

    # Measure badge size with Pillow
    dummy = Image.new("RGB", (10, 10))
    d_draw = ImageDraw.Draw(dummy)
    nb = d_draw.textbbox((0, 0), label_name, font=font)
    pb = d_draw.textbbox((0, 0), label_pct, font=font)
    name_w = nb[2] - nb[0]
    pct_w = pb[2] - pb[0]
    text_h = max(nb[3] - nb[1], pb[3] - pb[1])

    pad_x = int(round(18 * scale))
    pad_y = int(round(12 * scale))
    gap = int(round(10 * scale))
    badge_w = pad_x * 2 + name_w + gap + pct_w
    badge_h = pad_y * 2 + text_h + int(round(6 * scale))

    if cx_px is not None and cy_px is not None and radius_px is not None:
        icx = int(round(cx_px))
        icy = int(round(cy_px))
        ir = max(22, int(round(radius_px)))

        # Gold circle
        cv2.circle(out, (icx, icy), ir, GOLD_BGR, line_w, lineType=cv2.LINE_AA)
        # 4 cardinal ticks (N/S/E/W) protruding slightly outside the circle
        tick_in = max(4, int(ir * 0.14))
        tick_out = max(8, int(ir * 0.24))
        cv2.line(out, (icx, icy - ir + tick_in), (icx, icy - ir - tick_out), GOLD_BGR, line_w, cv2.LINE_AA)
        cv2.line(out, (icx, icy + ir - tick_in), (icx, icy + ir + tick_out), GOLD_BGR, line_w, cv2.LINE_AA)
        cv2.line(out, (icx - ir + tick_in, icy), (icx - ir - tick_out, icy), GOLD_BGR, line_w, cv2.LINE_AA)
        cv2.line(out, (icx + ir - tick_in, icy), (icx + ir + tick_out, icy), GOLD_BGR, line_w, cv2.LINE_AA)

        # Place badge upper-right of reticle (flip left if tight on right edge)
        offset_x = int(ir * 0.95 + 24 * scale)
        offset_y = int(ir * 0.78 + 20 * scale)
        go_right = (icx + offset_x + badge_w + 16) <= w
        if go_right:
            bx0 = min(w - badge_w - 14, icx + offset_x)
            by0 = max(14, icy - offset_y - badge_h // 2)
            # Arrow from upper-right rim of circle to left edge of badge
            ang = math.radians(-38)
            ax0 = int(round(icx + ir * math.cos(ang)))
            ay0 = int(round(icy + ir * math.sin(ang)))
            ax1 = bx0 - 4
            ay1 = by0 + badge_h // 2
        else:
            bx0 = max(14, icx - offset_x - badge_w)
            by0 = max(14, icy - offset_y - badge_h // 2)
            ang = math.radians(-142)
            ax0 = int(round(icx + ir * math.cos(ang)))
            ay0 = int(round(icy + ir * math.sin(ang)))
            ax1 = bx0 + badge_w + 4
            ay1 = by0 + badge_h // 2

        cv2.arrowedLine(
            out,
            (ax0, ay0),
            (ax1, ay1),
            GOLD_BGR,
            max(2, line_w - 1),
            tipLength=0.16,
            line_type=cv2.LINE_AA,
        )
    else:
        bx0 = max(14, w - badge_w - 20)
        by0 = 20

    bx1 = min(w - 6, bx0 + badge_w)
    by1 = min(h - 6, by0 + badge_h)

    # Render rounded dark badge + gold border + crisp CJK text via Pillow
    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    rad = max(10, int(round(14 * scale)))
    draw.rounded_rectangle(
        [bx0, by0, bx1, by1],
        radius=rad,
        fill=(30, 34, 42),
        outline=GOLD_RGB,
        width=max(2, int(round(2.5 * scale))),
    )
    ty = by0 + (by1 - by0 - text_h) // 2 - nb[1]
    tx_name = bx0 + pad_x
    tx_pct = tx_name + name_w + gap
    draw.text((tx_name, ty), label_name, font=font, fill=(248, 250, 252))
    draw.text((tx_pct, ty), label_pct, font=font, fill=_hex_to_rgb(emotion_color_hex))

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _draw_top4_and_chart_panel(
    panel_w: int,
    panel_h: int,
    emotions: list[EmotionSpec],
    times: np.ndarray,
    stacked_curves: np.ndarray,
    current_idx: int,
    current_top4: list[dict],
    t_start: float,
    current_time: float,
) -> np.ndarray:
    """Render the #16171C bottom/right analytics card: Top-4 ticker + growing 100% stacked chart."""
    canvas = np.full((panel_h, panel_w, 3), CARD_DARK, dtype=np.uint8)
    scale = max(0.7, min(panel_w, panel_h) / 680.0)

    ticker_h = max(56, int(round(panel_h * 0.14)))
    pad_l = max(54, int(round(64 * scale)))
    pad_r = max(24, int(round(28 * scale)))
    pad_t = ticker_h + int(round(14 * scale))
    pad_b = max(38, int(round(44 * scale)))

    chart_x0 = pad_l
    chart_x1 = max(chart_x0 + 40, panel_w - pad_r)
    chart_y0 = pad_t
    chart_y1 = max(chart_y0 + 40, panel_h - pad_b)
    chart_w = chart_x1 - chart_x0
    chart_h = chart_y1 - chart_y0

    # 1. Draw Y-axis gridlines (0%, 25%, 50%, 75%, 100%)
    for pct in (0, 25, 50, 75, 100):
        yy = int(round(chart_y1 - (pct / 100.0) * chart_h))
        cv2.line(canvas, (chart_x0, yy), (chart_x1, yy), GRID_BGR, 1, cv2.LINE_AA)

    # 2. Draw growing 100% stacked area from 0 -> current_idx across chart_x0 .. chart_x1
    n_pts = max(1, current_idx + 1)
    # Use smooth subsampled x coordinates across the whole chart width (growing leftward compression)
    xs = np.linspace(chart_x0, chart_x1, num=max(2, n_pts), dtype=np.float32)
    if n_pts == 1:
        # Repeat single point horizontally so a 1-frame slice renders cleanly
        slice_cum = np.repeat(stacked_curves[:, :1], 2, axis=1)
    else:
        slice_cum = stacked_curves[:, :n_pts]

    # Resample smoothly along X for curved edges when n_pts >= 2
    target_cols = min(chart_w, max(60, n_pts * 8))
    x_dense = np.linspace(chart_x0, chart_x1, num=target_cols, dtype=np.float32)
    x_int = np.round(x_dense).astype(np.int32)

    n_em = len(emotions)
    y_layers = np.zeros((n_em + 1, target_cols), dtype=np.float32)
    y_layers[0, :] = chart_y1

    for e_idx in range(n_em):
        vals = np.interp(x_dense, xs, slice_cum[e_idx])
        y_layers[e_idx + 1, :] = chart_y1 - (vals / 100.0) * chart_h

    # Ensure top edge hits 100% cleanly
    y_layers[n_em, :] = chart_y0

    band_labels: list[tuple[int, int, str, bool]] = []
    for e_idx, spec in enumerate(emotions):
        y_bot = np.round(y_layers[e_idx]).astype(np.int32)
        y_top = np.round(y_layers[e_idx + 1]).astype(np.int32)
        poly_pts = np.concatenate(
            [
                np.stack([x_int, y_top], axis=1),
                np.stack([x_int[::-1], y_bot[::-1]], axis=1),
            ],
            axis=0,
        ).reshape((-1, 1, 2))
        cv2.fillPoly(canvas, [poly_pts], _hex_to_bgr(spec.color), lineType=cv2.LINE_AA)

        # Find best interior label placement
        thickness = y_bot - y_top
        best_col = int(np.argmax(thickness))
        max_thick = float(thickness[best_col])
        wide_cols = int(np.sum(thickness >= 18))
        if max_thick >= 26 and wide_cols >= max(8, target_cols // 10):
            lx = int(x_int[best_col])
            ly = int((y_top[best_col] + y_bot[best_col]) * 0.5)
            vertical = max_thick > 55 and wide_cols < target_cols // 4
            band_labels.append((lx, ly, spec.name, vertical))

    # 3. White vertical playhead on right edge with circular markers at 0% and 100%
    cv2.line(canvas, (chart_x1, chart_y0), (chart_x1, chart_y1), WHITE_BGR, max(2, int(round(2.5 * scale))), cv2.LINE_AA)
    marker_r = max(4, int(round(5 * scale)))
    cv2.circle(canvas, (chart_x1, chart_y0), marker_r, WHITE_BGR, -1, cv2.LINE_AA)
    cv2.circle(canvas, (chart_x1, chart_y1), marker_r, WHITE_BGR, -1, cv2.LINE_AA)

    # 4. Pillow pass for Top-4 ticker row, Y/X axis labels, and in-band Chinese labels
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    # Left amber pulse icon + Top-4 ticker items
    ticker_font = _load_cjk_font(max(16, int(round(22 * scale))), bold=True)
    pulse_x = 20
    pulse_y = ticker_h // 2
    pulse_pts = [
        (pulse_x, pulse_y),
        (pulse_x + 6, pulse_y),
        (pulse_x + 10, pulse_y - 9),
        (pulse_x + 15, pulse_y + 10),
        (pulse_x + 20, pulse_y - 6),
        (pulse_x + 25, pulse_y + 4),
        (pulse_x + 30, pulse_y),
    ]
    draw.line(pulse_pts, fill=(247, 157, 69), width=max(2, int(round(2.5 * scale))))

    cur_x = pulse_x + 44
    dot_r = max(5, int(round(6 * scale)))
    item_gap = max(14, int(round(22 * scale)))
    for item in current_top4[:4]:
        name = str(item.get("name", ""))
        score_int = int(round(float(item.get("score", 0))))
        rgb = _hex_to_rgb(str(item.get("color", "#8AC4F2")))
        draw.ellipse(
            [cur_x, pulse_y - dot_r, cur_x + dot_r * 2, pulse_y + dot_r],
            fill=rgb,
        )
        cur_x += dot_r * 2 + 7
        txt = f"{name} {score_int}%"
        tb = draw.textbbox((0, 0), txt, font=ticker_font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        draw.text((cur_x, pulse_y - th // 2 - tb[1]), txt, font=ticker_font, fill=(240, 244, 250))
        cur_x += tw + item_gap
        if cur_x > panel_w - 40:
            break

    # Divider below ticker
    draw.line([(16, ticker_h), (panel_w - 16, ticker_h)], fill=(42, 46, 56), width=1)

    # Y-axis percentage labels
    axis_font = _load_cjk_font(max(12, int(round(14 * scale))), bold=False)
    for pct in (0, 25, 50, 75, 100):
        yy = int(round(chart_y1 - (pct / 100.0) * chart_h))
        lbl = f"{pct}%"
        tb = draw.textbbox((0, 0), lbl, font=axis_font)
        draw.text(
            (chart_x0 - (tb[2] - tb[0]) - 8, yy - (tb[3] - tb[1]) // 2 - tb[1]),
            lbl,
            font=axis_font,
            fill=MUTED_RGB,
        )

    # X-axis dynamic timestamps
    span = max(0.1, current_time - t_start)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = int(round(chart_x0 + frac * chart_w))
        t_val = t_start + frac * span
        lbl = f"{t_val:.1f}s" if span < 12 else f"{int(round(t_val))}s"
        tb = draw.textbbox((0, 0), lbl, font=axis_font)
        draw.text((tx - (tb[2] - tb[0]) // 2, chart_y1 + 8), lbl, font=axis_font, fill=MUTED_RGB)

    # In-band bold dark Chinese labels
    band_font = _load_cjk_font(max(15, int(round(19 * scale))), bold=True)
    for lx, ly, name, vertical in band_labels:
        tb = draw.textbbox((0, 0), name, font=band_font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        if not vertical:
            px = max(chart_x0 + 8, min(chart_x1 - tw - 8, lx - tw // 2))
            py = max(chart_y0 + 4, min(chart_y1 - th - 4, ly - th // 2))
            draw.text((px, py - tb[1]), name, font=band_font, fill=(18, 22, 28))
        else:
            lbl_img = Image.new("RGBA", (tw + 8, th + 8), (0, 0, 0, 0))
            ld = ImageDraw.Draw(lbl_img)
            ld.text((4, 4 - tb[1]), name, font=band_font, fill=(18, 22, 28, 240))
            rot = lbl_img.rotate(90, expand=True)
            rx = max(chart_x0 + 4, min(chart_x1 - rot.width - 4, lx - rot.width // 2))
            ry = max(chart_y0 + 4, min(chart_y1 - rot.height - 4, ly - rot.height // 2))
            pil_img.paste(rot, (rx, ry), rot)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _interpolate_frame_state(
    frames: list[EmotionFrame],
    emotions: list[EmotionSpec],
    t: float,
) -> tuple[Optional[FaceBox], dict[str, float], str, float, list[dict]]:
    """Interpolate face geometry & 10-emotion weights smoothly at timestamp t."""
    if not frames:
        norm = normalize_emotions({}, emotions)
        dom = max(norm.keys(), key=lambda k: norm[k])
        return None, norm, dom, norm[dom], compute_top4(norm, emotions)

    if t <= frames[0].time_sec or len(frames) == 1:
        f = frames[0]
        return f.face, f.emotions, f.dominant_emotion, f.dominant_score, f.top4
    if t >= frames[-1].time_sec:
        f = frames[-1]
        return f.face, f.emotions, f.dominant_emotion, f.dominant_score, f.top4

    # Binary search bracketing frames
    lo, hi = 0, len(frames) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if frames[mid].time_sec <= t:
            lo = mid
        else:
            hi = mid

    f0, f1 = frames[lo], frames[hi]
    dt = max(1e-6, f1.time_sec - f0.time_sec)
    alpha = max(0.0, min(1.0, (t - f0.time_sec) / dt))

    blended = {
        e.name: f0.emotions.get(e.name, 0.0) * (1.0 - alpha) + f1.emotions.get(e.name, 0.0) * alpha
        for e in emotions
    }
    norm = normalize_emotions(blended, emotions)
    dom = max(norm.keys(), key=lambda k: norm[k])
    dom_score = round(norm[dom], 2)
    top4 = compute_top4(norm, emotions)

    face: Optional[FaceBox] = None
    if f0.face is not None and f1.face is not None:
        dist = math.hypot(f1.face.cx - f0.face.cx, f1.face.cy - f0.face.cy)
        if dist > 0.25:
            # PIP jump: snap cleanly to nearest frame
            face = f0.face if alpha < 0.5 else f1.face
        else:
            cx = f0.face.cx * (1.0 - alpha) + f1.face.cx * alpha
            cy = f0.face.cy * (1.0 - alpha) + f1.face.cy * alpha
            r = f0.face.radius * (1.0 - alpha) + f1.face.radius * alpha
            w = f0.face.w * (1.0 - alpha) + f1.face.w * alpha
            h = f0.face.h * (1.0 - alpha) + f1.face.h * alpha
            face = FaceBox(
                x=max(0.0, cx - w * 0.5),
                y=max(0.0, cy - h * 0.5),
                w=w,
                h=h,
                cx=cx,
                cy=cy,
                radius=r,
                confidence=f0.face.confidence * (1.0 - alpha) + f1.face.confidence * alpha,
            )
    else:
        face = f0.face if alpha < 0.5 else f1.face

    return face, norm, dom, dom_score, top4


def _compose_output_frame(
    layout_mode: str,
    out_w: int,
    out_h: int,
    src_bgr: np.ndarray,
    face: Optional[FaceBox],
    dominant_emotion: str,
    dominant_score: float,
    emotions: list[EmotionSpec],
    times: np.ndarray,
    stacked_curves: np.ndarray,
    curve_idx: int,
    top4: list[dict],
    t_start: float,
    current_time: float,
) -> np.ndarray:
    color_map = {e.name: e.color for e in emotions}
    dom_color = color_map.get(dominant_emotion, "#4CC7AA")
    canvas = np.full((out_h, out_w, 3), BG_DARK, dtype=np.uint8)

    if layout_mode == "vertical_3panel":
        top_h = int(round(out_h * 0.32))
        mid_h = int(round(out_h * 0.30))
        bot_h = out_h - top_h - mid_h

        face_panel, reticle = _crop_facecam_panel(src_bgr, face, out_w, top_h)
        cx, cy, r = reticle if reticle else (None, None, None)
        face_panel = draw_reticle_and_badge(face_panel, cx, cy, r, dominant_emotion, dominant_score, dom_color)
        mid_panel, *_ = _fit_into_box(src_bgr, out_w, mid_h, BG_DARK)
        bot_panel = _draw_top4_and_chart_panel(
            out_w, bot_h, emotions, times, stacked_curves, curve_idx, top4, t_start, current_time
        )

        canvas[0:top_h, :] = face_panel
        canvas[top_h : top_h + mid_h, :] = mid_panel
        canvas[top_h + mid_h :, :] = bot_panel
        return canvas

    if layout_mode == "landscape_bottom":
        top_h = int(round(out_h * 0.66))
        bot_h = out_h - top_h
        left_w = int(round(out_w * 0.68))
        right_w = out_w - left_w

        left_panel, *_ = _fit_into_box(src_bgr, left_w, top_h, BG_DARK)
        face_panel, reticle = _crop_facecam_panel(src_bgr, face, right_w, top_h)
        cx, cy, r = reticle if reticle else (None, None, None)
        face_panel = draw_reticle_and_badge(face_panel, cx, cy, r, dominant_emotion, dominant_score, dom_color)
        bot_panel = _draw_top4_and_chart_panel(
            out_w, bot_h, emotions, times, stacked_curves, curve_idx, top4, t_start, current_time
        )

        canvas[0:top_h, 0:left_w] = left_panel
        canvas[0:top_h, left_w:] = face_panel
        canvas[top_h:, :] = bot_panel
        return canvas

    if layout_mode == "portrait_side":
        left_w = int(round(out_w * 0.50))
        right_w = out_w - left_w
        top_r_h = int(round(out_h * 0.44))
        bot_r_h = out_h - top_r_h

        left_panel, *_ = _fit_into_box(src_bgr, left_w, out_h, BG_DARK)
        face_panel, reticle = _crop_facecam_panel(src_bgr, face, right_w, top_r_h)
        cx, cy, r = reticle if reticle else (None, None, None)
        face_panel = draw_reticle_and_badge(face_panel, cx, cy, r, dominant_emotion, dominant_score, dom_color)
        bot_panel = _draw_top4_and_chart_panel(
            right_w, bot_r_h, emotions, times, stacked_curves, curve_idx, top4, t_start, current_time
        )

        canvas[:, 0:left_w] = left_panel
        canvas[0:top_r_h, left_w:] = face_panel
        canvas[top_r_h:, left_w:] = bot_panel
        return canvas

    # portrait_bottom
    top_h = int(round(out_h * 0.62))
    bot_h = out_h - top_h
    top_panel, scale, ox, oy, nw, nh = _fit_into_box(src_bgr, out_w, top_h, BG_DARK)
    if face is not None:
        fcx = ox + face.cx * nw
        fcy = oy + face.cy * nh
        fr = face.radius * min(nw, nh)
    else:
        fcx, fcy, fr = None, None, None
    top_panel = draw_reticle_and_badge(top_panel, fcx, fcy, fr, dominant_emotion, dominant_score, dom_color)
    bot_panel = _draw_top4_and_chart_panel(
        out_w, bot_h, emotions, times, stacked_curves, curve_idx, top4, t_start, current_time
    )
    canvas[0:top_h, :] = top_panel
    canvas[top_h:, :] = bot_panel
    return canvas


def _has_audio_stream(source_path: str) -> bool:
    try:
        container = av.open(source_path)
        try:
            return any(s.type == "audio" for s in container.streams)
        finally:
            container.close()
    except Exception:
        return False


def _iter_video_frames(
    source_path: str,
    t_start: float,
    t_end: float,
):
    """Yield (time_sec, bgr_ndarray) sequentially over [t_start, t_end] via PyAV."""
    container = av.open(source_path)
    try:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            return
        v_stream = v_streams[0]
        v_stream.thread_type = "AUTO"
        if t_start > 0.25:
            container.seek(int(max(0.0, t_start - 0.5) * av.time_base))
        for frame in container.decode(v_stream):
            t = float(frame.time) if frame.time is not None else 0.0
            if t + 0.08 < t_start:
                continue
            if t > t_end + 0.25:
                break
            yield t, frame.to_ndarray(format="bgr24")
    finally:
        container.close()


def render_annotated_video(
    result: AnalysisResult,
    render_config: Optional[RenderConfig] = None,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> str:
    """Render adaptive annotated MP4 with face reticle, Top-4 ticker, and growing stacked area chart."""
    cfg = render_config or RenderConfig()
    layout_mode, out_w, out_h = resolve_render_layout(cfg, result.width, result.height)
    out_fps = max(1, int(cfg.fps))

    if cfg.output_path:
        out_path = Path(cfg.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = get_job_dir(result.job_id) / "rendered.mp4"

    frames = result.frames
    if not frames:
        raise ValueError("AnalysisResult contains no frames to render")

    emotions = result.emotions or list(DEFAULT_EMOTIONS)
    t_start = float(result.summary.get("analyzed_start_sec", frames[0].time_sec))
    t_end = float(result.summary.get("analyzed_end_sec", frames[-1].time_sec))
    if t_end <= t_start:
        t_end = t_start + max(1.0, len(frames) / 2.0)

    duration = max(0.2, t_end - t_start)
    total_out_frames = max(2, int(round(duration * out_fps)))
    out_times = np.linspace(t_start, t_end, num=total_out_frames, endpoint=False, dtype=np.float64)

    # Precompute interpolated smooth timeline for every output frame
    interp_states: list[tuple[Optional[FaceBox], dict[str, float], str, float, list[dict]]] = []
    stacked_curves = np.zeros((len(emotions), total_out_frames), dtype=np.float32)

    for idx, t in enumerate(out_times):
        face, norm, dom, dom_score, top4 = _interpolate_frame_state(frames, emotions, float(t))
        interp_states.append((face, norm, dom, dom_score, top4))
        running = 0.0
        for e_idx, spec in enumerate(emotions):
            running += norm.get(spec.name, 0.0)
            stacked_curves[e_idx, idx] = running

    # Build FFmpeg encoding command piping raw BGR24 frames
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    use_audio = bool(cfg.include_audio and _has_audio_stream(result.source_path))
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(out_fps),
        "-i",
        "pipe:0",
    ]
    if use_audio:
        cmd.extend([
            "-ss",
            f"{t_start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            result.source_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
        ])
    else:
        cmd.extend(["-an"])

    cmd.extend([
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.stdin is None:
        raise RuntimeError("Failed to open stdin pipe to ffmpeg")

    frame_iter = _iter_video_frames(result.source_path, t_start, t_end)
    cur_src_t, cur_src_img = next(frame_iter, (t_start, None))
    next_pair = next(frame_iter, None)

    if cur_src_img is None:
        cur_src_img = np.full((max(64, result.height), max(64, result.width), 3), BG_DARK, dtype=np.uint8)

    try:
        for idx, t in enumerate(out_times):
            while next_pair is not None and abs(next_pair[0] - t) <= abs(cur_src_t - t):
                cur_src_t, cur_src_img = next_pair
                next_pair = next(frame_iter, None)

            face, _, dom, dom_score, top4 = interp_states[idx]
            composed = _compose_output_frame(
                layout_mode=layout_mode,
                out_w=out_w,
                out_h=out_h,
                src_bgr=cur_src_img,
                face=face,
                dominant_emotion=dom,
                dominant_score=dom_score,
                emotions=emotions,
                times=out_times,
                stacked_curves=stacked_curves,
                curve_idx=idx,
                top4=top4,
                t_start=t_start,
                current_time=float(t),
            )
            proc.stdin.write(composed.tobytes())

            if progress_cb and (idx % max(1, out_fps // 2) == 0 or idx == total_out_frames - 1):
                progress_cb(
                    round((idx + 1) / float(total_out_frames), 4),
                    "rendering",
                    f"正在渲染视频帧 {idx + 1}/{total_out_frames} ({layout_mode})",
                )
    finally:
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg render failed (code {ret}): {err_msg}")

    # Persist output_video_path to job status if job directory exists
    if load_job_status(result.job_id) is not None:
        save_job_status(
            result.job_id,
            status="completed",
            progress=1.0,
            stage="rendered",
            message=f"已导出视频 ({layout_mode}, {out_w}x{out_h})",
            output_video_path=str(out_path),
        )

    return str(out_path)
