"""Runner, configs, aggregation and the paper exporter (schema only, on synthetic data)."""

import copy
import glob

import numpy as np
import pandas as pd
import pytest

from tia.experiments import export_paper_data as X
from tia.experiments.aggregate import summarise_rows
from tia.experiments.runner import cell_list, plan_summary, run_config, validate_config
from tia.experiments.theory_validation import run_theory_validation
from tia.utils.io import deep_merge, load_config
from tia.utils.validation import ConfigError

EXPECTED_CELLS = {"rq1": 1200, "rq2": 1500, "rq3": 1600, "rq4": 240, "rq5": 50}


@pytest.mark.parametrize("path", sorted(glob.glob("configs/**/*.yaml", recursive=True)))
def test_every_config_loads_and_validates(path, in_repo):
    cfg = load_config(path)
    if (
        cfg.get("experiment") == "theory_validation"
        or "steps" in cfg
        or "parts" in cfg
        or path.endswith("default.yaml")
    ):
        return  # default.yaml is the base every RQ config extends
    validate_config(cfg)
    assert len(cell_list(cfg)) > 0
    assert cfg["result_type"] in ("real_experiment", "synthetic_smoke_test")
    if "/smoke/" in path:
        assert cfg["result_type"] == "synthetic_smoke_test"


@pytest.mark.parametrize("rq,n", EXPECTED_CELLS.items())
def test_rq_cell_counts_and_seeds(rq, n, in_repo):
    cfg = load_config(f"configs/{rq}.yaml")
    plan = plan_summary(cfg)
    assert plan["cells"] == n
    assert cfg["result_type"] == "real_experiment"
    assert len(cfg["seeds"]) >= 5 and cfg["eval"]["episodes"] >= 100


def test_validate_config_rejects_undefined_ids(in_repo):
    cfg = load_config("configs/smoke/scripted_smoke.yaml")
    bad = copy.deepcopy(cfg)
    bad["evaluate_controllers"] = ["nope"]
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["controllers"].append({"id": "x", "kind": "cdz", "base": "missing"})
    with pytest.raises(ConfigError):
        validate_config(bad)


def test_deep_merge_replaces_lists():
    assert deep_merge({"a": [1, 2], "b": {"c": 1, "d": 2}}, {"a": [3], "b": {"c": 5}}) == {
        "a": [3],
        "b": {"c": 5, "d": 2},
    }


@pytest.fixture(scope="module")
def scripted_run(tmp_path_factory):
    import os

    from conftest import REPO

    out = tmp_path_factory.mktemp("scripted")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        cfg = load_config("configs/smoke/scripted_smoke.yaml")
        cfg["checkpoint_root"] = str(out / "checkpoints")
        run_config(cfg, out / "run", stage="all")
    finally:
        os.chdir(cwd)
    return out / "run"


def test_runner_outputs_and_run_record(scripted_run):
    from tia.utils.provenance import load_run_record, validate_run_record

    rec = load_run_record(scripted_run)
    assert rec["result_type"] == "synthetic_smoke_test" and not validate_run_record(rec)
    assert rec["solver_settings"]["stages_completed"] == ["prepare", "run", "evaluate"]
    raw = pd.read_csv(scripted_run / "raw_results.csv")
    summary = pd.read_csv(scripted_run / "summary.csv")
    assert len(raw) == 27 * 4 and len(summary) == 27
    assert (raw["result_type"] == "synthetic_smoke_test").all()
    cert = summary[summary["controller"] == "cdz_linear"]
    assert cert["certified"].all()


def test_certificate_holds_for_certified_wrapper_within_budget(scripted_run):
    raw = pd.read_csv(scripted_run / "raw_results.csv")
    r = raw[(raw["controller"] == "cdz_linear") & np.isclose(raw["eps"], 0.05)]
    assert r["cert_holds"].astype(bool).all()
    assert (r["cert_switches_att"] <= r["cert_Md_att"]).all()


def test_run_stage_resumes(scripted_run, in_repo):
    """A second run stage skips finished cells (resumable)."""
    from tia.experiments.runner import stage_run

    cfg = load_config("configs/smoke/scripted_smoke.yaml")
    cfg["checkpoint_root"] = str(scripted_run.parent / "checkpoints")
    assert stage_run(cfg, scripted_run) == 0


def test_summarise_rows_matches_summary(scripted_run):
    raw = pd.read_csv(scripted_run / "raw_results.csv")
    raw["variant"] = raw["variant"].fillna("")
    s = summarise_rows(raw, ["turnover_att"])
    ref = pd.read_csv(scripted_run / "summary.csv")
    assert np.allclose(np.sort(s["turnover_att_mean"].to_numpy()), np.sort(ref["turnover_att_mean"].to_numpy()))


def test_exporter_schemas_on_synthetic_summary(scripted_run, tmp_path):
    """Schema of the paper files, computed from a synthetic summary (never exported to a paper)."""
    s = pd.read_csv(scripted_run / "summary.csv")
    X.export_table1(s.assign(attack="tia_pgd"), tmp_path, ["portfolio"])
    t1 = pd.read_csv(tmp_path / "main_table.csv")
    assert {"turnover_induced_mean", "fees_induced_mean", "task_return_clean_mean"} <= set(t1.columns)
    adaptive = s[s["attack"] == "tia_adaptive"].copy()
    X.export_rq4(adaptive, tmp_path, "portfolio", cdz_id="cdz_linear", hyst_id="hyrl_linear")
    rq4 = pd.read_csv(tmp_path / "rq4_adaptive.csv")
    assert list(rq4.columns[:3]) == ["ratio", "cdz", "hyst"]  # schema of results/placeholder/rq4_adaptive.csv
    X.export_table2(s.assign(variant="full_defense"), tmp_path)
    assert (tmp_path / "ablation.tex").read_text().count("\\\\") == len(X.TABLE2_ROWS)


def test_export_theory_writes_paper_files(tmp_path, repo):
    cfg = load_config(repo / "configs/smoke/theory_validation_smoke.yaml")["theory_validation"]
    run_theory_validation(cfg, tmp_path / "run")
    written = X.export_theory(tmp_path / "run", tmp_path / "paper")
    names = {p.name for p in written}
    assert {"thmA_frequency.csv", "thmB_phase.csv", "thmB_frequency.csv", "table_validation.tex", "values.tex"} <= names
    vals = (tmp_path / "paper/results/theory/values.tex").read_text()
    assert "\\newcommand{\\valThmATurnoverRatio}" in vals


def test_theory_value_macros_reproduce_draft_text_numbers(repo):
    """The numbers quoted in the abstract and Secs. 4 and 8.2 follow from the result files."""
    a = pd.read_csv(repo / "tests/data/draft_theory/thmA_frequency.csv")
    b = pd.read_csv(repo / "tests/data/draft_theory/thmB_phase.csv")
    v = X.theory_value_macros(a, b)
    assert (v["valThmATurnoverClean"], v["valThmATurnoverAttacked"], v["valThmATurnoverRatio"]) == (
        "511",
        "4{,}096",
        "8.0",
    )
    assert (v["valThmALossAttacked"], v["valThmATurnoverWrapped"], v["valThmALossWrapped"]) == ("0.025", "88", "0.048")
    assert (v["valThmBCountBelow"], v["valThmBCountAbove"], v["valThmBCountSixty"]) == ("279", "5{,}273", "9{,}865")
    assert v["valThmAWrapperReduction"] == "46" and v["valThmASwitchReductionPct"] == "99"
    assert (v["valThmACoarseTurnoverClean"], v["valThmACoarseTurnoverAttacked"]) == ("12.85", "12.96")
    assert (v["valThmASwitchesRaw"], v["valThmASwitchesWrappedAttacked"], v["valThmASwitchesWrappedClean"]) == (
        "40{,}960", "414", "227")
    assert (v["valThmCBound"], v["valThmBCountClean"]) == ("4{,}400", "36.9")
    assert v["valThmCBoundSlack"] in ("10", "11")               # the draft says "about ten"
