"""Run records.

Every run writes ``outputs/<run_id>/run_record.json`` with the code version (git commit
when available, otherwise a content hash of ``src/``), the resolved config, seeds, package
versions, hardware description (no host name, user name or absolute path), start and end
time, solver settings, environment steps and a ``result_type`` that is exactly one of
``synthetic_smoke_test`` or ``real_experiment``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata as md
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .io import read_json, write_json

RESULT_TYPES = ("synthetic_smoke_test", "real_experiment")
SYNTHETIC_LABEL = "synthetic smoke-test output, not a paper result"
RUN_RECORD = "run_record.json"
_PACKAGES = ("numpy", "scipy", "pandas", "gymnasium", "torch", "stable-baselines3", "mujoco", "matplotlib")
REQUIRED_FIELDS = (
    "run_id", "result_type", "code_version", "config", "seeds", "package_versions",
    "hardware", "start_time", "end_time", "label",
)


def _src_root() -> Path:
    return Path(__file__).resolve().parents[1]


def content_hash(root: Path | None = None) -> str:
    """sha256 over the sorted relative paths and bytes of all ``.py`` files under ``root``."""
    root = root or _src_root()
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_commit(root: Path | None = None) -> str | None:
    root = root or _src_root()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else None


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    versions["python"] = platform.python_version()
    return versions


def hardware() -> dict[str, Any]:
    """Machine description without identifying information."""
    info: dict[str, Any] = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["cuda_available"] = False
    return info


def now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()


@dataclass
class RunRecord:
    run_id: str
    result_type: str
    config: dict[str, Any]
    seeds: list[int]
    start_time: str = field(default_factory=now_iso)
    end_time: str | None = None
    code_version: dict[str, Any] = field(default_factory=dict)
    package_versions: dict[str, str | None] = field(default_factory=package_versions)
    hardware: dict[str, Any] = field(default_factory=hardware)
    solver_settings: dict[str, Any] = field(default_factory=dict)
    environment_steps: int = 0
    datasets: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    label: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.result_type not in RESULT_TYPES:
            raise ValueError(f"result_type must be one of {RESULT_TYPES}, got {self.result_type!r}")
        if not self.code_version:
            self.code_version = {"git_commit": git_commit(), "content_hash": content_hash()}
        if not self.label:
            self.label = SYNTHETIC_LABEL if self.result_type == "synthetic_smoke_test" else "real_experiment"

    def finish(self, outputs: list[str] | None = None) -> None:
        self.end_time = now_iso()
        if outputs is not None:
            self.outputs = sorted(outputs)

    def write(self, run_dir: str | Path) -> Path:
        path = Path(run_dir) / RUN_RECORD
        write_json(path, asdict(self))
        return path


def load_run_record(run_dir: str | Path) -> dict[str, Any]:
    return read_json(Path(run_dir) / RUN_RECORD)


def validate_run_record(record: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty if the record is complete)."""
    problems = [f"missing field {k}" for k in REQUIRED_FIELDS if k not in record]
    rtype = record.get("result_type")
    if rtype not in RESULT_TYPES:
        problems.append(f"invalid result_type {rtype!r}")
    code = record.get("code_version") or {}
    if not (code.get("git_commit") or code.get("content_hash")):
        problems.append("no code version (git commit or content hash)")
    if not record.get("end_time"):
        problems.append("run did not finish (no end_time)")
    if rtype == "synthetic_smoke_test" and record.get("label") != SYNTHETIC_LABEL:
        problems.append("synthetic run without the synthetic label")
    return problems


def make_run_id(prefix: str) -> str:
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}_{stamp}_{os.getpid()}"


def label_synthetic_csv(path: str | Path) -> None:
    """Append a ``result_type`` column with value ``synthetic_smoke_test`` to a CSV written by a
    synthetic run, so the label travels with the file (the paper schema of real runs is untouched)."""
    path = Path(path)
    lines = path.read_text().splitlines()
    if not lines or lines[0].split(",")[-1] == "result_type":
        return
    out = [lines[0] + ",result_type"] + [ln + ",synthetic_smoke_test" for ln in lines[1:] if ln]
    path.write_text("\n".join(out) + "\n")
