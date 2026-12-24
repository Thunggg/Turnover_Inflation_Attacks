"""Run every numerical check of ``tia.theory.checks`` and write
``theory_checks.csv`` and ``theory_checks.md`` into the run folder.

These are checks of the draft's mathematics on small instances, not paper results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..theory.checks import run_all_checks
from ..utils.provenance import RunRecord


def verify_theory(run_dir: Path, fast: bool = True, seed: int = 0) -> tuple[Path, bool]:
    run_dir.mkdir(parents=True, exist_ok=True)
    record = RunRecord(run_id=run_dir.name, result_type="synthetic_smoke_test" if fast else "real_experiment",
                       config={"experiment": "verify_theory", "fast": fast, "seed": seed}, seeds=[seed],
                       notes="numerical checks of the draft's formal results (not paper results)")
    results = run_all_checks(fast=fast, seed=seed)
    out = run_dir
    df = pd.DataFrame([r.as_dict() for r in results])
    if fast:
        df["result_type"] = "synthetic_smoke_test"
    df.to_csv(out / "theory_checks.csv", index=False)
    lines = ["# Theory checks", "", f"mode: {'fast' if fast else 'full'}; seed {seed}; "
             f"{int(df['holds'].sum())} of {len(df)} checks hold.", "",
             "| check | statement | quantity | empirical | bound | holds | kind | tolerance | n | notes |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(f"| {r.name} | {r.statement} | {r.quantity} | {r.empirical:.6g} | {r.bound:.6g} | "
                     f"{'yes' if r.holds else '**NO**'} | {r.kind} | {r.tolerance} | {r.n} | {r.notes} |")
    (out / "theory_checks.md").write_text("\n".join(lines) + "\n")
    record.finish(["theory_checks.csv", "theory_checks.md"])
    record.write(run_dir)
    return out / "theory_checks.csv", bool(df["holds"].all())
