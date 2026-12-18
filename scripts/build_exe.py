"""Build the standalone Windows desktop + CLI PyInstaller bundle."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "packaging" / "vea.spec"
DIST_DIR = REPO_ROOT / "dist" / "VideoExpressionAnalyzer"


def _verify_inputs() -> None:
    required = [
        REPO_ROOT / "frontend" / "dist" / "index.html",
        REPO_ROOT / "agent-skill" / "SKILL.md",
        REPO_ROOT / "src" / "vea" / "engine" / "assets" / "face_detection_yunet_2023mar.onnx",
        SPEC_PATH,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required build inputs:\n  - " + "\n  - ".join(missing)
        )


def _format_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    return f"{mb:.2f} MB ({num_bytes:,} bytes)"


def main() -> int:
    _verify_inputs()

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(SPEC_PATH),
    ]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        print(f"PyInstaller failed with exit code {proc.returncode}", file=sys.stderr)
        return proc.returncode

    desktop_exe = DIST_DIR / "VideoExpressionAnalyzer.exe"
    cli_exe = DIST_DIR / "vea-cli.exe"
    internal_dir = DIST_DIR / "_internal"

    for artifact in (desktop_exe, cli_exe, internal_dir):
        if not artifact.exists():
            print(f"Expected build artifact missing: {artifact}", file=sys.stderr)
            return 1

    internal_bytes = sum(p.stat().st_size for p in internal_dir.rglob("*") if p.is_file())
    print("\nBuild succeeded:")
    print(f"  Desktop EXE : {desktop_exe} [{_format_size(desktop_exe.stat().st_size)}]")
    print(f"  CLI EXE     : {cli_exe} [{_format_size(cli_exe.stat().st_size)}]")
    print(f"  Shared deps : {internal_dir} [{_format_size(internal_bytes)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
