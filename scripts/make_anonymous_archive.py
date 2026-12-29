#!/usr/bin/env python
"""Build an anonymous source archive for review.

    python scripts/make_anonymous_archive.py --output dist/tia_artifact.zip     (or .tar.gz)

Excludes _backup/, _paper_src/, outputs/ (except .gitkeep), caches, VCS metadata and
build products; normalises owner, group and timestamps in the archive headers; refuses to build
if an identifying pattern is found in an included text file.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {"_backup", "_paper_src", ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                "dist", "build", ".venv", "venv", ".ipynb_checkpoints", ".tox", "paper_AI", "review", "audits"}
EXCLUDE_FILES = {"checklist-usenix-security27.md", "excution-checklist.md"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".ipynb", ".egg-info", ".zip", ".pt", ".pkl", ".npz",
                  ".fdb_latexmk", ".fls", ".synctex.gz", ".aux", ".log", ".out", ".bbl", ".blg", ".toc"}
TEXT_SUFFIX = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".sh", ".csv", ".json", ".tex", ".cff", ""}
IDENTIFYING = [
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),          # e-mail addresses
    re.compile(r"(/home/|/Users/|[A-Za-z]:\\Users\\)[A-Za-z0-9_.-]+"),       # absolute home paths
    re.compile(r"\b(54\.158\.225\.64|184\.198\.91\.59|172\.31\.\d+\.\d+|ec2-[0-9-]+)\b", re.IGNORECASE),
]
# Checked via SHA-256 prefix so sensitive words never appear literally in this script.
FORBIDDEN_WORD_HASHES = {
    "b4d7f34f7fe0f2c2", "47f50cd230d189cf", "560b14e5c4a4c8d5", "5d6ebc05d0f2e099",
}
ALLOWED_EMAILS = {"noreply@example.org"}


def included(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDE_DIRS or p.endswith(".egg-info") for p in parts):
        return False
    if rel.as_posix() in EXCLUDE_FILES or rel.as_posix().startswith("paper/audit/"):
        return False
    if parts[0] == "outputs":
        return rel.name == ".gitkeep"
    return rel.suffix not in EXCLUDE_SUFFIX


def scan(path: Path, extra: list[re.Pattern[str]]) -> list[str]:
    if path.suffix not in TEXT_SUFFIX or path.stat().st_size > 5_000_000:
        return []
    text = path.read_text(errors="ignore")
    hits = []
    for pat in IDENTIFYING + extra:
        for m in pat.finditer(text):
            if m.group(0) in ALLOWED_EMAILS:
                continue
            if path.name in ("make_anonymous_archive.py", "test_anonymity.py") and pat is IDENTIFYING[1]:
                continue
            hits.append(f"{path.relative_to(ROOT)}: {m.group(0)!r}")
    for w in set(re.findall(r"[A-Za-z0-9]+", text.lower())):
        if hashlib.sha256(w.encode()).hexdigest()[:16] in FORBIDDEN_WORD_HASHES:
            hits.append(f"{path.relative_to(ROOT)}: forbidden hash match")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="dist/tia_artifact.zip")
    ap.add_argument("--forbid", action="append", default=[],
                    help="extra regular expression that must not occur (e.g. an author or institution name)")
    a = ap.parse_args()
    extra = [re.compile(p, re.IGNORECASE) for p in a.forbid]
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p.relative_to(ROOT)))
    hits = [h for f in files for h in scan(f, extra)]
    if hits:
        print("identifying content found; archive not built:", *hits, sep="\n  ", file=sys.stderr)
        return 1
    out = Path(a.output)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    def mode(f: Path) -> int:
        return 0o755 if f.suffix == ".sh" or f.parent.name == "scripts" else 0o644

    if out.suffix == ".zip":
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zi = zipfile.ZipInfo("tia_artifact/" + f.relative_to(ROOT).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                zi.external_attr = mode(f) << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, f.read_bytes())
    else:
        with tarfile.open(out, "w:gz") as tar:
            for f in files:
                info = tarfile.TarInfo(name="tia_artifact/" + f.relative_to(ROOT).as_posix())
                data = f.read_bytes()
                info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0, 0, "", ""
                info.mode = mode(f)
                tar.addfile(info, io.BytesIO(data))
    print(f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out.name}: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
