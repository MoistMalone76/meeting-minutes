"""Thin launcher: starts the real-time transcription server in its own
console window. Built into 'Live Transcription.exe' with PyInstaller."""
import os
import socket
import subprocess
import sys

if getattr(sys, "frozen", False):
    # One-file EXE: __file__ lives in PyInstaller's temp dir; the EXE's
    # directory is where our project files are.
    HERE = os.path.dirname(os.path.abspath(sys.executable))
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "mcp-server", "realtime_server.py")


def port_open(port=8765):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_python():
    candidates = [
        os.environ.get("PYTHON"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    import shutil

    return shutil.which("python") or "python"


if __name__ == "__main__":
    try:
        if port_open():
            # Already running - do nothing rather than spawn a dead second server.
            sys.exit(0)
        if not os.path.isfile(SERVER):
            raise FileNotFoundError(SERVER)
        subprocess.Popen(
            [find_python(), SERVER],
            cwd=os.path.dirname(SERVER),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    except Exception as e:
        print("Could not start the live transcription server:", e)
        input("Press Enter to close...")
