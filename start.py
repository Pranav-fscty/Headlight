# /// script
# requires-python = ">=3.10"
# ///
"""Starts Headlight: uv run start.py

It installs what the server needs into backend/.venv, starts it, and opens the page.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

BACKEND = Path(__file__).resolve().parent / "backend"
GET_UV = "https://docs.astral.sh/uv/getting-started/installation/"


def free_port() -> int:
    """8000, or the next one that no other program is using."""
    for port in range(8000, 8100):
        with socket.socket() as probe:
            if os.name != "nt":  # On Windows this option would allow a port that is in use.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    sys.exit("Ports 8000 to 8099 are all in use. Close another program and try again.")


def open_when_ready(url: str) -> None:
    """The page opens as soon as the server answers. It shows by itself how the model loads."""
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        try:
            with direct.open(f"{url}/api/health", timeout=5) as answer:
                json.load(answer)
            break
        except (OSError, ValueError):
            time.sleep(0.5)
    print(f"\nHeadlight is running at {url}\nTo stop it, press Ctrl+C here.\n", flush=True)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Headlight on this computer.")
    parser.add_argument("--gpu", action="store_true", help="run the models on an NVIDIA GPU")
    gpu = parser.parse_args().gpu

    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        sys.exit(f"Headlight needs uv. Install it, open a new terminal and try again:\n{GET_UV}")
    if gpu and sys.platform == "darwin":
        sys.exit("--gpu needs an NVIDIA GPU, which a Mac does not have. Leave it out.")

    # uv sets VIRTUAL_ENV for this script. The server has an environment of its own.
    env = {name: value for name, value in os.environ.items() if name != "VIRTUAL_ENV"}
    env["HEADLIGHT_DEVICE"] = "cuda" if gpu else "cpu"

    print("Checking what is installed. The first time, this downloads PyTorch.", flush=True)
    build = "cu132" if gpu else "cpu"
    # --inexact keeps the test tools, if someone installed them.
    sync = [uv, "sync", "--locked", "--no-dev", "--inexact", "--extra", build]
    if subprocess.run(sync, cwd=BACKEND, env=env).returncode:
        sys.exit("\nThe installation did not finish. The lines above say why.")

    # --no-sync, because uv would otherwise replace the PyTorch build that was just picked.
    run = [uv, "run", "--no-sync"]
    if gpu:
        check = "import sys, torch; sys.exit(not torch.cuda.is_available())"
        if subprocess.run([*run, "python", "-c", check], cwd=BACKEND, env=env).returncode:
            sys.exit(
                "\nPyTorch cannot use a GPU here. Update the NVIDIA driver and try again,"
                "\nor leave out --gpu to run on the processor."
            )
    elif shutil.which("nvidia-smi"):
        print("This computer has an NVIDIA GPU. To use it: uv run start.py --gpu", flush=True)

    port = free_port()
    threading.Thread(
        target=open_when_ready, args=(f"http://localhost:{port}",), daemon=True
    ).start()
    serve = [*run, "uvicorn", "headlight.main:app", "--port", str(port), "--log-level", "warning"]
    server = subprocess.Popen(serve, cwd=BACKEND, env=env)
    while True:
        try:
            sys.exit(server.wait())
        except KeyboardInterrupt:
            # Ctrl+C reaches the server too. Wait for it to stop.
            continue


if __name__ == "__main__":
    main()
