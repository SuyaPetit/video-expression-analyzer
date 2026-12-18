"""Filesystem job storage for Video Expression Analyzer."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vea import runtime
from vea.models import AnalysisResult

PROJECT_ROOT = runtime.get_app_dir()


def get_data_dir() -> Path:
    """Return the root data directory (overrideable via VEA_DATA_DIR)."""
    return runtime.get_data_dir()


def get_jobs_root() -> Path:
    """Return the root jobs directory."""
    root = get_data_dir() / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_job_id(job_id: str) -> str:
    if not job_id or not re.fullmatch(r"[A-Za-z0-9._-]+", job_id) or ".." in job_id:
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return job_id


def create_job_id() -> str:
    """Generate a unique, filesystem-safe job identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"{stamp}_{suffix}"


def get_job_dir(job_id: str) -> Path:
    """Return (and ensure) the directory for a given job_id."""
    clean_id = _validate_job_id(job_id)
    job_dir = get_jobs_root() / clean_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def _write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_job_status(
    job_id: str,
    status: str,
    progress: float = 0.0,
    stage: str = "",
    message: str = "",
    source_path: str | None = None,
    output_video_path: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Persist status.json for a job while preserving existing metadata fields."""
    job_dir = get_job_dir(job_id)
    status_file = job_dir / "status.json"
    existing = _read_json(status_file) or {}

    now_iso = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "job_id": job_id,
        "status": status,
        "progress": round(float(progress), 4),
        "stage": stage,
        "message": message,
        "created_at": created_at or existing.get("created_at") or now_iso,
        "source_path": source_path if source_path is not None else existing.get("source_path", ""),
        "output_video_path": (
            output_video_path
            if output_video_path is not None
            else existing.get("output_video_path")
        ),
    }
    _write_json(status_file, payload)
    return payload


def load_job_status(job_id: str) -> dict[str, Any] | None:
    """Load status.json for a job, or None if not found."""
    clean_id = _validate_job_id(job_id)
    status_file = get_jobs_root() / clean_id / "status.json"
    return _read_json(status_file)


def save_result(result: AnalysisResult) -> Path:
    """Save result.json and meta.json for a completed AnalysisResult."""
    job_dir = get_job_dir(result.job_id)
    result_path = job_dir / "result.json"
    meta_path = job_dir / "meta.json"

    tmp_result = result_path.with_suffix(".json.tmp")
    tmp_result.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    tmp_result.replace(result_path)

    existing_status = load_job_status(result.job_id) or {}
    meta_payload = {
        "job_id": result.job_id,
        "source_path": result.source_path,
        "duration_sec": result.duration_sec,
        "fps": result.fps,
        "width": result.width,
        "height": result.height,
        "backend": result.backend,
        "frame_count": len(result.frames),
        "transcript_count": len(result.transcript),
        "summary": result.summary,
        "created_at": result.created_at,
        "output_video_path": existing_status.get("output_video_path"),
    }
    _write_json(meta_path, meta_payload)
    return result_path


def load_result(job_id: str) -> AnalysisResult | None:
    """Load AnalysisResult from result.json, or None if missing."""
    clean_id = _validate_job_id(job_id)
    result_path = get_jobs_root() / clean_id / "result.json"
    if not result_path.exists():
        return None
    return AnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    """List saved jobs ordered newest first, combining status.json and meta.json."""
    root = get_jobs_root()
    items: list[dict[str, Any]] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        status_data = _read_json(entry / "status.json")
        meta_data = _read_json(entry / "meta.json")
        if not status_data and not meta_data:
            continue
        record: dict[str, Any] = {}
        if meta_data:
            record.update(meta_data)
        if status_data:
            record.update(status_data)
        record.setdefault("job_id", entry.name)
        record.setdefault("created_at", "")
        items.append(record)

    items.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
    return items[:limit]
