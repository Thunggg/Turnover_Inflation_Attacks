"""CLI and scripts: help texts, demo, theory checks, export refusal, output scan."""

import subprocess
import sys

import pytest

from tia.cli import main

SCRIPTS = ["run_synthetic_demo.py", "run_experiment.py", "export_for_paper.py", "make_plots.py",
           "make_anonymous_archive.py"]


def test_module_help(repo):
    out = subprocess.run([sys.executable, "-m", "tia.cli", "--help"], capture_output=True, text=True, cwd=repo)
    assert out.returncode == 0 and "Draining the Fee Budget" in out.stdout
    for cmd in ("demo", "run", "theory-validate", "verify-theory", "plots", "export", "plan", "check-outputs"):
        assert cmd in out.stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_help(script, repo):
    out = subprocess.run([sys.executable, f"scripts/{script}", "--help"], capture_output=True, text=True, cwd=repo)
    assert out.returncode == 0, out.stderr


def test_run_all_ec2_shell_syntax(repo):
    assert subprocess.run(["bash", "-n", "scripts/run_all_ec2.sh"], cwd=repo).returncode == 0


@pytest.fixture(scope="module")
def demo_out(tmp_path_factory):
    import os

    from conftest import REPO

    out = tmp_path_factory.mktemp("demo")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        assert main(["--outputs", str(out), "demo", "--config", "configs/synthetic_demo.yaml"]) == 0
    finally:
        os.chdir(cwd)
    return out


def test_demo_outputs_are_labelled(demo_out):
    from tia.utils.provenance import SYNTHETIC_LABEL, load_run_record

    root = demo_out / "synthetic_demo"
    assert load_run_record(root)["result_type"] == "synthetic_smoke_test"
    for sub in ("theory_checks", "theory_validation", "scripted_grid"):
        rec = load_run_record(root / sub)
        assert rec["result_type"] == "synthetic_smoke_test" and rec["label"] == SYNTHETIC_LABEL
    for csv_path in root.rglob("*.csv"):
        header = csv_path.read_text().splitlines()[0].split(",")
        assert "result_type" in header, csv_path                   # label travels with every CSV
    pngs = list(root.rglob("*.png"))
    assert pngs and all(p.name.startswith("synthetic_smoke_test_") for p in pngs)
    assert main(["--outputs", str(demo_out), "check-outputs"]) == 0


def test_export_refuses_synthetic_runs(demo_out, tmp_path, capsys):
    rc = main(["export", "--input", str(demo_out / "synthetic_demo" / "theory_validation"),
               "--paper-dir", str(tmp_path)])
    assert rc == 2 and "synthetic_smoke_test" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_plots_and_plan(demo_out, in_repo, capsys):
    assert main(["plots", "--input", str(demo_out / "synthetic_demo" / "scripted_grid"),
                 "--output", str(demo_out / "synthetic_demo" / "scripted_grid" / "plots2")]) == 0
    assert main(["plan", "--config", "configs/rq4.yaml"]) == 0
    assert '"cells": 240' in capsys.readouterr().out


def test_verify_theory_cli(tmp_path):
    assert main(["--outputs", str(tmp_path), "verify-theory", "--run-id", "tc"]) == 0
    assert (tmp_path / "tc" / "theory_checks.csv").exists()


def test_rq_entry_point_smoke(tmp_path, in_repo):
    from tia.experiments import run_rq5

    assert run_rq5.main(["--smoke", "--outputs", str(tmp_path), "--stage", "all"]) == 0
    assert (tmp_path / "smoke_rq5_main" / "summary.csv").exists()
