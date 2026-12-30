"""Unified launcher for AI Document Assistant.

Starts all backend modules (FastAPI, extractor, chunker, vector store, LLM service,
audit logger) and serves the frontend dashboard (`static/index.html` + `static/app.js`)
together with one command via `npm run start` or `npm run dev`.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"
VENV_DIR = PROJECT_DIR / ".venv"

REQUIRED_FILES = [
    "config.py",
    "models.py",
    "extractor.py",
    "chunker.py",
    "vector_store.py",
    "llm_service.py",
    "audit_logger.py",
    "main.py",
    "static/index.html",
    "static/app.js",
]


def get_venv_python() -> Path:
    """Return the path to the Python interpreter inside `.venv` for this OS."""
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def ensure_venv(force_install: bool = False) -> Path:
    """Create `.venv` and install requirements if not yet set up."""
    venv_python = get_venv_python()

    if not venv_python.exists():
        print("[setup] Creating Python virtual environment in .venv ...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
        force_install = True

    if not force_install:
        # Quick check that core packages (uvicorn + fastapi) are installed
        probe = subprocess.run(
            [str(venv_python), "-c", "import fastapi, uvicorn, numpy, pypdf, docx"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode != 0:
            force_install = True

    if force_install:
        print(f"[setup] Installing dependencies from {REQUIREMENTS_FILE.name} ...")
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
            check=True,
        )

    return venv_python


def verify_all_files(venv_python: Path) -> None:
    """Verify every required backend/frontend file exists and imports cleanly."""
    missing = [rel for rel in REQUIRED_FILES if not (PROJECT_DIR / rel).exists()]
    if missing:
        raise SystemExit(f"[error] Missing required project files: {', '.join(missing)}")

    # Verify the full backend stack boots cleanly inside .venv
    check_code = (
        "import config, models, extractor, chunker, vector_store, llm_service, audit_logger, main; "
        "mode = main.vector_store.active_mode; "
        "docs = main.vector_store.total_documents; "
        "chunks = main.vector_store.total_chunks; "
        "print(f'[ready] All modules loaded | Mode: {mode.upper()} | Indexed: {docs} docs, {chunks} chunks')"
    )
    subprocess.run(
        [str(venv_python), "-c", check_code],
        cwd=str(PROJECT_DIR),
        check=True,
    )


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if a process is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Start AI Document Assistant (backend + frontend).")
    parser.add_argument("--dev", action="store_true", help="Enable auto-reload on file changes.")
    parser.add_argument("--setup", action="store_true", help="Create/refresh .venv and install requirements.")
    parser.add_argument("--test", action="store_true", help="Run the full pytest verification suite.")
    parser.add_argument("--check", action="store_true", help="Verify environment and all modules without starting server.")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"), help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")), help="Bind port (default: 8000).")
    args = parser.parse_args()

    venv_python = ensure_venv(force_install=args.setup)

    if args.setup:
        verify_all_files(venv_python)
        print("[setup] Setup complete. Run `npm run start` or `npm run dev` to launch the app.")
        return 0

    if args.test:
        print("[test] Running pytest suite...")
        result = subprocess.run(
            [str(venv_python), "-m", "pytest", "-v", "tests/test_pipeline.py"],
            cwd=str(PROJECT_DIR),
        )
        return result.returncode

    verify_all_files(venv_python)

    if args.check:
        print("[check] All backend and frontend files verified successfully.")
        return 0

    if is_port_in_use(args.host, args.port):
        print(f"[warn] Port {args.port} is already in use on {args.host}.")
        print(f"       Open http://{args.host}:{args.port} in your browser, or run with a different port:")
        print(f"       npm run start -- --port 8001")
        return 1

    print("=" * 64)
    print("  AI Document Assistant — Starting Backend API + Web UI")
    print(f"  App URL  : http://{args.host}:{args.port}")
    print(f"  API Docs : http://{args.host}:{args.port}/docs")
    print("  Press Ctrl+C to stop.")
    print("=" * 64)

    cmd = [
        str(venv_python),
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.dev:
        cmd.append("--reload")

    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_DIR))
        return result.returncode
    except KeyboardInterrupt:
        print("\n[stop] Server stopped cleanly.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
