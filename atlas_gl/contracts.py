"""One root for scene files and their assets. No dependency on the caller's cwd."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def project_file(value):
    p = (ROOT / value).resolve()
    if not p.is_relative_to(ROOT) or not p.is_file():
        raise ValueError("Expected an existing file in the checkout: " + str(value))
    return p
