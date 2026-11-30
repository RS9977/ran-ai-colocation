import os
import re
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TEXT = (".py", ".md", ".toml", ".yaml", ".yml", ".txt", ".cfg", ".gitignore", ".gitattributes")


def _files():
    try:
        out = subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True,
                             timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return [os.path.join(REPO, f) for f in out.stdout.split()]
    except OSError:
        pass
    skip = {".git", ".venv", "venv", "runs", "__pycache__", ".pytest_cache", ".ruff_cache"}
    found = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in skip and not d.endswith(".egg-info")]
        found += [os.path.join(root, f) for f in files]
    return found


def test_no_address_like_strings():
    for f in _files():
        if f.endswith(TEXT) or os.path.basename(f) in ("LICENSE",):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                assert not ADDRESS.search(fh.read()), f


def test_docs_have_no_review_log():
    with open(os.path.join(REPO, "docs", "DESIGN.md"), encoding="utf-8") as fh:
        assert "Review" + " log" not in fh.read()


def test_license():
    with open(os.path.join(REPO, "LICENSE"), encoding="utf-8") as fh:
        text = fh.read()
    assert "MIT License" in text and "Copyright (c) 2026 Reza Sajjadinasab" in text
