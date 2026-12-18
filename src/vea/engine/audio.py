"""Audio extraction, per-window RMS/onset analysis, and optional ASR transcription."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import av
import httpx
import imageio_ffmpeg
import numpy as np

from vea.models import TranscriptSegment


@dataclass
class AudioFeatures:
    """Time-aligned mono audio energy and onset features."""

    sample_rate: int
    duration_sec: float
    hop_sec: float
    times: list[float]
    rms: list[float]
    onset: list[float]


def _extract_pcm_via_av(
    source_path: str,
    target_sr: int = 16000,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> tuple[np.ndarray, int]:
    container = av.open(source_path)
    try:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros(0, dtype=np.float32), target_sr
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

        if start_sec and start_sec > 0:
            container.seek(int(start_sec * av.time_base))

        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            t = float(frame.time) if frame.time is not None else 0.0
            if start_sec is not None and t + 0.5 < start_sec:
                continue
            if end_sec is not None and t > end_sec + 0.2:
                break
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
            if arr.size:
                chunks.append(arr)

        if not chunks:
            return np.zeros(0, dtype=np.float32), target_sr
        pcm = np.concatenate(chunks)
        return pcm, target_sr
    finally:
        container.close()


def _extract_pcm_via_ffmpeg(
    source_path: str,
    target_sr: int = 16000,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> tuple[np.ndarray, int]:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and end_sec > 0:
        duration = max(0.1, end_sec - (start_sec or 0.0))
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend([
        "-i",
        source_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32), target_sr
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    return pcm, target_sr


def extract_audio_features(
    source_path: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    hop_sec: float = 0.25,
    sample_rate: int = 16000,
) -> AudioFeatures:
    """Extract normalized RMS energy and spectral/energy onset tempo over time."""
    try:
        pcm, sr = _extract_pcm_via_av(
            source_path, target_sr=sample_rate, start_sec=start_sec, end_sec=end_sec
        )
    except Exception:
        pcm, sr = _extract_pcm_via_ffmpeg(
            source_path, target_sr=sample_rate, start_sec=start_sec, end_sec=end_sec
        )

    if pcm.size == 0:
        return AudioFeatures(
            sample_rate=sr,
            duration_sec=0.0,
            hop_sec=hop_sec,
            times=[],
            rms=[],
            onset=[],
        )

    win_samples = max(1, int(sr * hop_sec))
    num_bins = max(1, int(np.ceil(pcm.size / float(win_samples))))
    raw_rms = np.zeros(num_bins, dtype=np.float32)
    t_offset = float(start_sec or 0.0)
    times: list[float] = []

    for i in range(num_bins):
        s = i * win_samples
        e = min(pcm.size, s + win_samples)
        seg = pcm[s:e]
        raw_rms[i] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        times.append(round(t_offset + (i + 0.5) * hop_sec, 4))

    p95 = float(np.percentile(raw_rms, 95)) if raw_rms.size else 1.0
    scale = max(p95, 1e-4)
    norm_rms = np.clip(raw_rms / scale, 0.0, 1.0)

    diff = np.maximum(0.0, np.diff(norm_rms, prepend=norm_rms[0]))
    onset_scale = max(float(np.percentile(diff, 95)) if diff.size else 1.0, 1e-4)
    norm_onset = np.clip(diff / onset_scale, 0.0, 1.0)

    return AudioFeatures(
        sample_rate=sr,
        duration_sec=float(pcm.size) / float(sr),
        hop_sec=hop_sec,
        times=times,
        rms=[round(float(v), 4) for v in norm_rms],
        onset=[round(float(v), 4) for v in norm_onset],
    )


def sample_audio_at(features: AudioFeatures, time_sec: float) -> tuple[float, float]:
    """Interpolate (rms, onset) at an arbitrary timestamp."""
    if not features.times:
        return 0.0, 0.0
    rms_val = float(np.interp(time_sec, features.times, features.rms))
    onset_val = float(np.interp(time_sec, features.times, features.onset))
    return rms_val, onset_val


def _write_temp_wav(source_path: str, start_sec: Optional[float], end_sec: Optional[float]) -> Optional[Path]:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and end_sec > 0:
        cmd.extend(["-t", f"{max(0.1, end_sec - (start_sec or 0.0)):.3f}"])
    cmd.extend(["-i", source_path, "-vn", "-ac", "1", "-ar", "16000", str(tmp_path)])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        return None
    return tmp_path


def transcribe_audio(
    source_path: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    model: Optional[str] = None,
) -> list[TranscriptSegment]:
    """Optional speech transcription via faster-whisper (local) or OpenAI Whisper API."""
    offset = float(start_sec or 0.0)
    wav_path = _write_temp_wav(source_path, start_sec, end_sec)
    if wav_path is None:
        return []

    try:
        # 1. Try local faster-whisper if installed
        try:
            from faster_whisper import WhisperModel  # type: ignore

            fw_model = WhisperModel("small", device="cpu", compute_type="int8")
            segments_iter, _ = fw_model.transcribe(str(wav_path), vad_filter=True)
            out: list[TranscriptSegment] = []
            for seg in segments_iter:
                text = (seg.text or "").strip()
                if text:
                    out.append(
                        TranscriptSegment(
                            start=round(offset + float(seg.start), 2),
                            end=round(offset + float(seg.end), 2),
                            text=text,
                        )
                    )
            return out
        except Exception:
            pass

        # 2. Try OpenAI-compatible /audio/transcriptions if API key is provided
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            return []

        base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/audio/transcriptions"
        whisper_model = model or "whisper-1"
        with wav_path.open("rb") as fh:
            files = {"file": ("audio.wav", fh, "audio/wav")}
            data = {"model": whisper_model, "response_format": "verbose_json"}
            headers = {"Authorization": f"Bearer {resolved_key}"}
            resp = httpx.post(url, headers=headers, data=data, files=files, timeout=90.0)
            if resp.status_code >= 400:
                return []
            payload = resp.json()

        segments = payload.get("segments") or []
        if segments:
            return [
                TranscriptSegment(
                    start=round(offset + float(seg.get("start", 0.0)), 2),
                    end=round(offset + float(seg.get("end", 0.0)), 2),
                    text=str(seg.get("text", "")).strip(),
                )
                for seg in segments
                if str(seg.get("text", "")).strip()
            ]
        full_text = str(payload.get("text", "")).strip()
        if full_text:
            return [TranscriptSegment(start=round(offset, 2), end=round(float(end_sec or offset + 5.0), 2), text=full_text)]
        return []
    except Exception:
        return []
    finally:
        wav_path.unlink(missing_ok=True)
