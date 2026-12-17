"""Submission hygiene check: no absolute filesystem paths anywhere in the package.

Scans text files (.md, .py, .json, .txt, .csv) plus the XML parts of the Word documents,
and reports any drive-letter path or POSIX home path. `https://` is explicitly allowed.

    python code/check_paths.py [root]
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

TEXT_EXT = {".md", ".py", ".json", ".txt", ".csv", ".yml", ".yaml", ".cfg", ".toml"}
SKIP_DIRS = {"_cache", ".git", "__pycache__", ".ipynb_checkpoints", ".venv", "venv"}

# drive letter followed by a separator, or a POSIX home directory
DRIVE = re.compile(r"\b[A-Za-z]:[\\/]")
HOME = re.compile(r"(?<![\w.])/(Users|home)/")
ALLOWED = ("http://", "https://")


def scan_text(path: Path) -> list[tuple[int, str]]:
    out = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return out
    for i, line in enumerate(lines, 1):
        for rx in (DRIVE, HOME):
            for m in rx.finditer(line):
                # ignore the scheme separator that appears inside URLs
                prefix = line[: m.start()]
                if any(prefix.endswith(a) for a in ALLOWED):
                    continue
                if any(a in line for a in ALLOWED) and m.start() < 8:
                    continue
                out.append((i, line.strip()[:120]))
    return out


def scan_docx(path: Path) -> list[tuple[int, str]]:
    hits = []
    try:
        with zipfile.ZipFile(path) as z:
            xml = "".join(z.read(n).decode("utf-8", "ignore")
                          for n in z.namelist() if n.endswith(".xml"))
    except (zipfile.BadZipFile, OSError):
        return hits
    for rx in (DRIVE, HOME):
        for m in rx.finditer(xml):
            hits.append((0, xml[max(0, m.start() - 40): m.start() + 40]))
    return hits


def main(argv=None) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[1]
    problems = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix in TEXT_EXT:
            hits = scan_text(p)
        elif p.suffix == ".docx":
            hits = scan_docx(p)
        else:
            continue
        for line_no, snippet in hits:
            problems += 1
            print(f"{p.relative_to(root)}:{line_no}: {snippet}")
    if problems:
        print(f"\n{problems} absolute-path occurrence(s) found")
        return 1
    print(f"clean: no absolute filesystem paths under {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
