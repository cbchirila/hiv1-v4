"""Shared helper for thematic result paths; creates the destination directory."""
from pathlib import Path
import os
import sys


def configure_console():
    """Keep Windows console and redirected logs UTF-8, including direct runs."""
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(encoding="utf-8", errors="backslashreplace")


configure_console()

def result_file(root, category, name):
    path = Path(root) / category / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

PROJECT_ROOT = Path(__file__).resolve().parent

def result_root(step, project_dir=PROJECT_ROOT):
    """Default output directory, independent of the working directory."""
    return Path(project_dir).resolve() / f"results - step{step}"
