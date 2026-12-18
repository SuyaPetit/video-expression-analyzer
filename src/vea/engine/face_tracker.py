"""Face detection (YuNet ONNX + optional MediaPipe/Haar), PIP-corner jump re-acquisition, and EMA smoothing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vea.models import FaceBox
from vea.runtime import get_yunet_model_path

_YUNET_MODEL = get_yunet_model_path()


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class FaceTracker:
    """Tracks the primary speaker's face across frames with EMA smoothing and occlusion hold."""

    def __init__(
        self,
        ema_alpha: float = 0.35,
        jump_threshold: float = 0.25,
        max_hold_sec: float = 1.5,
        rescan_interval: int = 12,
        score_threshold: float = 0.50,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.jump_threshold = jump_threshold
        self.max_hold_sec = max_hold_sec
        self.rescan_interval = rescan_interval
        self.score_threshold = score_threshold

        self._yunet = self._try_init_yunet(score_threshold)
        self._yunet_input_size: tuple[int, int] = (0, 0)
        self._mp_detector = self._try_init_mediapipe()

        # Optional Haar fallback only on OpenCV builds that still ship CascadeClassifier
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        cascades_dir = Path(getattr(getattr(cv2, "data", None), "haarcascades", ""))
        self._frontal = self._load_cascade(cascade_cls, cascades_dir / "haarcascade_frontalface_default.xml")
        self._alt2 = self._load_cascade(cascade_cls, cascades_dir / "haarcascade_frontalface_alt2.xml")
        self._profile = self._load_cascade(cascade_cls, cascades_dir / "haarcascade_profileface.xml")

        self._last_box: Optional[FaceBox] = None
        self._last_seen_time: float = -1e9
        self._frame_count: int = 0
        self._pending_jump_box: Optional[FaceBox] = None
        self._pending_jump_hits: int = 0

    @staticmethod
    def _try_init_yunet(score_threshold: float):
        model_path = get_yunet_model_path()
        if not model_path.exists() or not hasattr(cv2, "FaceDetectorYN"):
            return None
        try:
            return cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (320, 320),
                score_threshold,
                0.3,
                5000,
            )
        except Exception:
            return None

    @staticmethod
    def _load_cascade(cascade_cls, path: Path):
        if cascade_cls is None or not path.exists():
            return None
        try:
            clf = cascade_cls(str(path))
            return None if clf.empty() else clf
        except Exception:
            return None

    @staticmethod
    def _try_init_mediapipe():
        try:
            import mediapipe as mp  # type: ignore

            return mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.45
            )
        except Exception:
            return None

    def reset(self) -> None:
        """Reset temporal tracker state between videos."""
        self._last_box = None
        self._last_seen_time = -1e9
        self._frame_count = 0
        self._pending_jump_box = None
        self._pending_jump_hits = 0

    def _detect_yunet(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        if self._yunet is None:
            return []
        sh, sw = frame_bgr.shape[:2]
        if sw < 16 or sh < 16:
            return []
        if self._yunet_input_size != (sw, sh):
            self._yunet.setInputSize((sw, sh))
            self._yunet_input_size = (sw, sh)
        _, faces = self._yunet.detect(frame_bgr)
        if faces is None:
            return []
        out: list[tuple[int, int, int, int, float]] = []
        for row in faces:
            rx, ry, rw, rh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            conf = float(row[-1])
            if rw >= 12 and rh >= 12 and conf >= self.score_threshold:
                out.append((rx, ry, rw, rh, conf))
        return out

    def _detect_mediapipe(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        if self._mp_detector is None:
            return []
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._mp_detector.process(rgb)
        out: list[tuple[int, int, int, int, float]] = []
        if res and res.detections:
            for det in res.detections:
                bb = det.location_data.relative_bounding_box
                rx = int(max(0, bb.xmin * w))
                ry = int(max(0, bb.ymin * h))
                rw = int(max(1, bb.width * w))
                rh = int(max(1, bb.height * h))
                conf = float(det.score[0]) if det.score else 0.75
                out.append((rx, ry, rw, rh, conf))
        return out

    def _detect_haar(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        if self._frontal is None and self._alt2 is None and self._profile is None:
            return []
        sh, sw = frame_bgr.shape[:2]
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        min_side = max(24, int(min(sw, sh) * 0.04))
        for clf, weight in ((self._frontal, 0.85), (self._alt2, 0.82), (self._profile, 0.72)):
            if clf is None:
                continue
            rects = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_side, min_side))
            if len(rects) > 0:
                return [(int(x), int(y), int(w), int(h), weight) for (x, y, w, h) in rects]
        return []

    def _detect_in_image(
        self,
        frame_bgr: np.ndarray,
        max_dim: int = 960,
    ) -> list[FaceBox]:
        fh, fw = frame_bgr.shape[:2]
        scale = min(1.0, max_dim / float(max(fw, fh)))
        if scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (max(64, int(fw * scale)), max(64, int(fh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr

        sh, sw = small.shape[:2]
        raw_candidates = self._detect_yunet(small)
        if not raw_candidates:
            raw_candidates = self._detect_mediapipe(small)
        if not raw_candidates:
            raw_candidates = self._detect_haar(small)

        boxes: list[FaceBox] = []
        min_orig = float(min(fw, fh))
        for rx, ry, rw, rh, conf in raw_candidates:
            nx = _clamp(rx / float(sw), 0.0, 1.0)
            ny = _clamp(ry / float(sh), 0.0, 1.0)
            nw = _clamp(rw / float(sw), 0.01, 1.0 - nx)
            nh = _clamp(rh / float(sh), 0.01, 1.0 - ny)
            cx = _clamp(nx + nw * 0.5, 0.0, 1.0)
            cy = _clamp(ny + nh * 0.5, 0.0, 1.0)
            r_px = max(nw * fw, nh * fh) * 0.62
            radius = _clamp(r_px / max(1.0, min_orig), 0.02, 0.48)

            # Slight preference for primary/larger high-confidence speaker face over tiny background icons
            area_bonus = min(0.08, (nw * nh) * 1.5)
            rank_score = _clamp(conf + area_bonus, 0.0, 1.0)
            boxes.append(
                FaceBox(
                    x=round(nx, 5),
                    y=round(ny, 5),
                    w=round(nw, 5),
                    h=round(nh, 5),
                    cx=round(cx, 5),
                    cy=round(cy, 5),
                    radius=round(radius, 5),
                    confidence=round(_clamp(conf, 0.0, 1.0), 4),
                )
            )
            _ = rank_score

        # Sort by confidence weighted with face area so main speaker wins over tiny background faces
        boxes.sort(key=lambda b: b.confidence + min(0.12, (b.w * b.h) * 2.5), reverse=True)
        return boxes

    def _detect_near_last(self, frame_bgr: np.ndarray, last: FaceBox) -> Optional[FaceBox]:
        fh, fw = frame_bgr.shape[:2]
        pad_x = max(last.w * 1.4, 0.14)
        pad_y = max(last.h * 1.4, 0.18)
        x0 = max(0, int((last.cx - pad_x) * fw))
        y0 = max(0, int((last.cy - pad_y) * fh))
        x1 = min(fw, int((last.cx + pad_x) * fw))
        y1 = min(fh, int((last.cy + pad_y) * fh))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None

        roi = frame_bgr[y0:y1, x0:x1]
        roi_boxes = self._detect_in_image(roi, max_dim=640)
        if not roi_boxes:
            return None

        rw = x1 - x0
        rh = y1 - y0
        min_roi = float(min(rw, rh))
        min_orig = float(min(fw, fh))

        best = roi_boxes[0]
        gx = (x0 + best.x * rw) / float(fw)
        gy = (y0 + best.y * rh) / float(fh)
        gw = (best.w * rw) / float(fw)
        gh = (best.h * rh) / float(fh)
        gcx = _clamp(gx + gw * 0.5, 0.0, 1.0)
        gcy = _clamp(gy + gh * 0.5, 0.0, 1.0)
        gradius = _clamp((best.radius * min_roi) / max(1.0, min_orig), 0.02, 0.48)
        return FaceBox(
            x=round(_clamp(gx, 0.0, 1.0), 5),
            y=round(_clamp(gy, 0.0, 1.0), 5),
            w=round(_clamp(gw, 0.01, 1.0), 5),
            h=round(_clamp(gh, 0.01, 1.0), 5),
            cx=round(gcx, 5),
            cy=round(gcy, 5),
            radius=round(gradius, 5),
            confidence=best.confidence,
        )

    def _smooth_box(self, prev: FaceBox, curr: FaceBox) -> FaceBox:
        a = self.ema_alpha
        cx = prev.cx * (1.0 - a) + curr.cx * a
        cy = prev.cy * (1.0 - a) + curr.cy * a
        radius = prev.radius * (1.0 - a) + curr.radius * a
        w = prev.w * (1.0 - a) + curr.w * a
        h = prev.h * (1.0 - a) + curr.h * a
        x = _clamp(cx - w * 0.5, 0.0, 1.0 - w)
        y = _clamp(cy - h * 0.5, 0.0, 1.0 - h)
        return FaceBox(
            x=round(x, 5),
            y=round(y, 5),
            w=round(w, 5),
            h=round(h, 5),
            cx=round(cx, 5),
            cy=round(cy, 5),
            radius=round(radius, 5),
            confidence=round(curr.confidence, 4),
        )

    def track_frame(self, frame_bgr: np.ndarray, time_sec: float = 0.0) -> Optional[FaceBox]:
        """Detect/track primary speaker face on a BGR frame with temporal smoothing."""
        self._frame_count += 1
        candidate: Optional[FaceBox] = None

        if self._last_box is not None:
            candidate = self._detect_near_last(frame_bgr, self._last_box)

        need_full_scan = candidate is None or (self._frame_count % self.rescan_interval == 0)
        if need_full_scan:
            full_boxes = self._detect_in_image(frame_bgr, max_dim=960)
            if full_boxes:
                if candidate is None:
                    candidate = full_boxes[0]
                elif self._last_box is not None:
                    top = full_boxes[0]
                    dist = math.hypot(top.cx - self._last_box.cx, top.cy - self._last_box.cy)
                    if dist > self.jump_threshold and top.confidence > candidate.confidence + 0.08:
                        if (
                            self._pending_jump_box is not None
                            and math.hypot(
                                top.cx - self._pending_jump_box.cx,
                                top.cy - self._pending_jump_box.cy,
                            )
                            < 0.12
                        ):
                            self._pending_jump_hits += 1
                        else:
                            self._pending_jump_box = top
                            self._pending_jump_hits = 1
                        if self._pending_jump_hits >= 2:
                            candidate = top
                            self._pending_jump_box = None
                            self._pending_jump_hits = 0
                    else:
                        self._pending_jump_box = None
                        self._pending_jump_hits = 0

        if candidate is not None:
            if self._last_box is None:
                smoothed = candidate
            else:
                dist = math.hypot(candidate.cx - self._last_box.cx, candidate.cy - self._last_box.cy)
                if dist > self.jump_threshold:
                    smoothed = candidate
                else:
                    smoothed = self._smooth_box(self._last_box, candidate)
            self._last_box = smoothed
            self._last_seen_time = time_sec
            return smoothed

        # Brief occlusion hold
        if self._last_box is not None and (time_sec - self._last_seen_time) <= self.max_hold_sec:
            held = self._last_box.model_copy(
                update={"confidence": round(max(0.1, self._last_box.confidence * 0.9), 4)}
            )
            self._last_box = held
            return held

        self._last_box = None
        return None
