"""Zero-API-key CPU emotion estimator combining facial cues, motion, and audio energy."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from vea.models import DEFAULT_EMOTIONS, EmotionSpec, FaceBox, compute_top4, normalize_emotions

__all__ = ["LocalEmotionEstimator", "normalize_emotions", "compute_top4"]


class LocalEmotionEstimator:
    """CPU-only multimodal heuristic estimator with temporal EMA smoothing."""

    def __init__(
        self,
        emotions: Optional[list[EmotionSpec]] = None,
        smooth_alpha: float = 0.42,
    ) -> None:
        self.emotions = emotions or list(DEFAULT_EMOTIONS)
        self.smooth_alpha = smooth_alpha
        self._prev_face: Optional[FaceBox] = None
        self._prev_scores: Optional[dict[str, float]] = None

    def reset(self) -> None:
        """Reset temporal state for a new video."""
        self._prev_face = None
        self._prev_scores = None

    def _extract_face_cues(
        self,
        frame_bgr: np.ndarray,
        face: Optional[FaceBox],
    ) -> dict[str, float]:
        """Extract normalized [0..1] visual expression cues from the face ROI."""
        fh, fw = frame_bgr.shape[:2]
        if face is None:
            # Frame-level motion/contrast fallback when face is temporarily absent
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            contrast = min(1.0, float(np.std(gray)) / 70.0)
            return {
                "brow_tension": 0.35 * contrast,
                "mouth_open": 0.20,
                "smile": 0.15,
                "jitter": 0.10,
                "has_face": 0.0,
            }

        x0 = max(0, int(face.x * fw))
        y0 = max(0, int(face.y * fh))
        x1 = min(fw, int((face.x + face.w) * fw))
        y1 = min(fh, int((face.y + face.h) * fh))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return {
                "brow_tension": 0.35,
                "mouth_open": 0.20,
                "smile": 0.15,
                "jitter": 0.15,
                "has_face": 0.5,
            }

        roi = cv2.resize(frame_bgr[y0:y1, x0:x1], (96, 96), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Brow/eye region tension (vertical/horizontal edge energy)
        brow = gray[14:42, 16:80]
        sobel_x = cv2.Sobel(brow, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(brow, cv2.CV_32F, 0, 1, ksize=3)
        brow_energy = float(np.mean(np.hypot(sobel_x, sobel_y)))
        brow_tension = float(np.clip((brow_energy - 14.0) / 45.0, 0.0, 1.0))

        # Mouth openness (dark ratio & vertical gradient in lower-center mouth box)
        mouth = gray[58:86, 22:74]
        face_median = float(np.median(gray))
        dark_pixels = float(np.mean(mouth < max(20.0, face_median * 0.58)))
        mouth_grad_y = float(np.mean(np.abs(cv2.Sobel(mouth, cv2.CV_32F, 0, 1, ksize=3))))
        mouth_open = float(np.clip(dark_pixels * 1.6 + (mouth_grad_y - 12.0) / 60.0, 0.0, 1.0))

        # Smile signal via mouth-corner upward contrast vs lower-center lip
        corner_l = float(np.mean(mouth[2:12, 2:12]))
        corner_r = float(np.mean(mouth[2:12, -12:-2]))
        center_m = float(np.mean(mouth[10:22, 18:34]))
        asymmetry_lift = np.clip(((corner_l + corner_r) * 0.5 - center_m) / 42.0, 0.0, 0.85)
        smile_score = float(np.clip(asymmetry_lift, 0.0, 1.0))

        # Head jitter between consecutive frames
        jitter = 0.0
        if self._prev_face is not None:
            dx = face.cx - self._prev_face.cx
            dy = face.cy - self._prev_face.cy
            dr = abs(face.radius - self._prev_face.radius)
            motion = math.hypot(dx, dy) + dr * 0.6
            # Large PIP corner jumps shouldn't spike emotion jitter
            if motion < 0.22:
                jitter = float(np.clip(motion / 0.045, 0.0, 1.0))
        self._prev_face = face

        return {
            "brow_tension": brow_tension,
            "mouth_open": mouth_open,
            "smile": smile_score,
            "jitter": jitter,
            "has_face": 1.0,
        }

    def _compute_raw_weights(
        self,
        cues: dict[str, float],
        audio_rms: float,
        audio_onset: float,
    ) -> dict[str, float]:
        brow = cues["brow_tension"]
        mouth = cues["mouth_open"]
        smile = cues["smile"]
        jitter = cues["jitter"]
        rms = float(np.clip(audio_rms, 0.0, 1.0))
        onset = float(np.clip(audio_onset, 0.0, 1.0))

        arousal = 0.45 * rms + 0.25 * onset + 0.18 * mouth + 0.12 * jitter
        calmness = max(0.0, 1.0 - arousal)

        logits: dict[str, float] = {
            "愤怒": 3.4 * (rms * 0.45 + brow * 0.35 + mouth * 0.20) * (1.0 - 0.65 * smile),
            "急躁": 2.9 * (onset * 0.40 + jitter * 0.35 + rms * 0.25),
            "激动": 3.1 * (arousal * 0.65 + (smile * 0.20 + mouth * 0.15)),
            "疑惑": 2.5 * (brow * 0.55 + (1.0 - rms) * 0.25 + jitter * 0.20) * (1.0 - 0.5 * smile),
            "戏谑": 3.0 * (smile * 0.60 + onset * 0.20 + (1.0 - brow) * 0.20),
            "苦笑": 2.7 * (smile * 0.50 + brow * 0.30 + calmness * 0.20),
            "专注": 3.1 * (calmness * 0.48 + (1.0 - jitter) * 0.32 + brow * 0.20) * (1.0 - 0.4 * smile),
            "平静": 3.0 * (calmness * 0.58 + (1.0 - brow) * 0.27 + (1.0 - mouth) * 0.15),
            "认真": 2.7 * ((1.0 - smile) * 0.40 + (1.0 - jitter) * 0.30 + brow * 0.30),
            "无奈": 2.3 * (calmness * 0.35 + brow * 0.35 + (1.0 - onset) * 0.30),
        }
        # Sharpen with softmax temperature so top 3-4 emotions dominate cleanly
        temp = 0.26
        max_l = max(logits.values())
        base_scores = {k: math.exp((v - max_l) / temp) * 100.0 for k, v in logits.items()}
        # Suppress tiny <1.5% noise tails slightly while keeping all 10 emotions valid
        base_scores = {k: (v if v >= 1.2 else v * 0.35) for k, v in base_scores.items()}

        names = [e.name for e in self.emotions]
        if set(names) == set(base_scores.keys()):
            return {n: base_scores[n] for n in names}

        # Custom emotion taxonomy fallback
        out: dict[str, float] = {}
        for idx, spec in enumerate(self.emotions):
            if spec.name in base_scores:
                out[spec.name] = base_scores[spec.name]
            else:
                phase = (idx + 1) * 0.7
                out[spec.name] = 8.0 + 18.0 * (0.5 + 0.5 * math.sin(phase + arousal * 3.14))
        return out

    @staticmethod
    def _build_note(dominant: str, cues: dict[str, float], audio_rms: float) -> str:
        if cues["has_face"] < 0.5:
            return f"{dominant} · 音频语调主导"
        if audio_rms > 0.65 or cues["mouth_open"] > 0.6:
            return f"{dominant} · 音量/口型明显增强"
        if cues["smile"] > 0.5:
            return f"{dominant} · 面部微表情上扬"
        if cues["jitter"] > 0.5:
            return f"{dominant} · 头部动态变化明显"
        return f"{dominant} · 神态平稳专注"

    def estimate_frame(
        self,
        frame_bgr: np.ndarray,
        face: Optional[FaceBox],
        audio_rms: float = 0.0,
        audio_onset: float = 0.0,
    ) -> tuple[dict[str, float], str, float, list[dict], str]:
        """Estimate normalized 10-emotion weights and top-4 ticker for one frame."""
        cues = self._extract_face_cues(frame_bgr, face)
        raw = self._compute_raw_weights(cues, audio_rms, audio_onset)
        current = normalize_emotions(raw, self.emotions)

        if self._prev_scores is not None and set(self._prev_scores.keys()) == set(current.keys()):
            a = self.smooth_alpha
            blended = {
                k: self._prev_scores[k] * (1.0 - a) + current[k] * a for k in current
            }
            smoothed = normalize_emotions(blended, self.emotions)
        else:
            smoothed = current

        self._prev_scores = smoothed
        dominant = max(smoothed.keys(), key=lambda k: smoothed[k])
        dominant_score = round(smoothed[dominant], 2)
        top4 = compute_top4(smoothed, self.emotions)
        note = self._build_note(dominant, cues, audio_rms)
        return smoothed, dominant, dominant_score, top4, note
