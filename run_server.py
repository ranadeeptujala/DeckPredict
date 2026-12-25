#!/usr/bin/env python3
"""Train card models if needed, then start the DeckPredict API (poker-themed toy)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CARD_MODEL = ROOT / "artifacts" / "cards" / "model.joblib"


def ensure_card_model() -> None:
    if CARD_MODEL.is_file():
        return
    print("No card model — running train_cards.py ...")
    subprocess.check_call([sys.executable, str(ROOT / "train_cards.py")], cwd=ROOT)


def _spyder_or_jupyter() -> bool:
    try:
        import asyncio

        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _serve_subprocess(host: str, port: int) -> None:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    print("Spyder/Jupyter: server started in a separate process.")
    print(f"PID {proc.pid} — stop with: kill {proc.pid}")
    print(f"API docs: http://127.0.0.1:{port}/docs")


def main() -> None:
    ensure_card_model()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    host = "0.0.0.0"
    port = 8000
    from app.project import PROJECT_NAME

    print(f"{PROJECT_NAME} — API docs: http://127.0.0.1:{port}/docs")
    print(f"Health: http://127.0.0.1:{port}/health")

    if _spyder_or_jupyter():
        _serve_subprocess(host, port)
        return

    import uvicorn

    print("Press Ctrl+C to stop.")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()