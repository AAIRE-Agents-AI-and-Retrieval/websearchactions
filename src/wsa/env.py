"""Shared .env loading used by both the wsa and sara packages."""

from __future__ import annotations

import os

from dotenv import load_dotenv


def load_env_file(path: str = ".env") -> None:
    """Load KEY=VALUE pairs from ``path`` into ``os.environ``.

    Missing files are ignored and variables that are already set are never overridden.
    """
    if not os.path.isfile(path):
        return
    load_dotenv(path, override=False, interpolate=False)
