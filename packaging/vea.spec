# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Video Expression Analyzer dual-EXE shared-_internal bundle."""

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
SRC_ROOT = REPO_ROOT / "src"

webview_submodules = collect_submodules(
    "webview",
    filter=lambda mod: not mod.startswith(
        (
            "webview.platforms.qt",
            "webview.platforms.gtk",
            "webview.platforms.cocoa",
            "webview.platforms.android",
            "webview.platforms.cef",
        )
    ),
)

mcp_submodules = collect_submodules(
    "mcp",
    filter=lambda mod: not mod.startswith("mcp.cli"),
)

hidden_imports = sorted(
    set(
        collect_submodules("vea")
        + collect_submodules("uvicorn")
        + mcp_submodules
        + webview_submodules
        + collect_submodules("clr_loader")
        + collect_submodules("pythonnet")
        + [
            "anyio._backends._asyncio",
            "av",
            "multipart",
            "python_multipart",
            "sse_starlette",
            "sse_starlette.sse",
        ]
    )
)

datas = [
    (str(REPO_ROOT / "frontend" / "dist"), "frontend/dist"),
    (str(REPO_ROOT / "agent-skill"), "agent-skill"),
    (str(SRC_ROOT / "vea" / "engine" / "assets" / "*.onnx"), "vea/engine/assets"),
]
datas += collect_data_files("imageio_ffmpeg")
datas += collect_data_files("webview")
datas += collect_data_files("clr_loader")
datas += collect_data_files("pythonnet")

binaries = []
binaries += collect_dynamic_libs("webview")
binaries += collect_dynamic_libs("clr_loader")
binaries += collect_dynamic_libs("pythonnet")
binaries += collect_dynamic_libs("onnxruntime")

excludes = [
    "PySide6",
    "PyQt5",
    "PyQt6",
    "shiboken6",
    "tkinter",
    "matplotlib",
    "pandas",
    "scipy",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
]

desktop_a = Analysis(
    [str(SRC_ROOT / "vea" / "desktop.py")],
    pathex=[str(SRC_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

cli_a = Analysis(
    [str(SRC_ROOT / "vea" / "cli.py")],
    pathex=[str(SRC_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

desktop_pyz = PYZ(desktop_a.pure)
cli_pyz = PYZ(cli_a.pure)

desktop_exe = EXE(
    desktop_pyz,
    desktop_a.scripts,
    [],
    exclude_binaries=True,
    name="VideoExpressionAnalyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

cli_exe = EXE(
    cli_pyz,
    cli_a.scripts,
    [],
    exclude_binaries=True,
    name="vea-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    desktop_exe,
    cli_exe,
    desktop_a.binaries,
    desktop_a.datas,
    cli_a.binaries,
    cli_a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VideoExpressionAnalyzer",
)
