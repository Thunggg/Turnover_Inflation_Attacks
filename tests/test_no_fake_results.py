"""Result integrity: every output folder has a run record; nothing claims real_experiment
without provenance; synthetic runs are never exported; no draft result number is hard-coded."""

import json
import re
from pathlib import Path

import pytest

from tia.experiments.demo import scan_outputs
from tia.experiments.export_paper_data import ExportRefused, check_exportable, export_runs
from tia.utils.provenance import RUN_RECORD, SYNTHETIC_LABEL, RunRecord, validate_run_record


def test_repository_outputs_folder_is_clean(repo):
    """Files under outputs/ either are .gitkeep or belong to a folder with a valid run record."""
    problems = scan_outputs(repo / "outputs")
    assert not problems, problems
    for rec in (repo / "outputs").rglob(RUN_RECORD):
        data = json.loads(rec.read_text())
        assert not validate_run_record(data), rec
        if data["result_type"] == "real_experiment":
            assert data["code_version"].get("git_commit") or data["code_version"].get("content_hash")
            assert data["config"] and data["end_time"] and data["package_versions"]


def test_scan_flags_files_without_run_record(tmp_path):
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose" / "table.csv").write_text("a,b\n1,2\n")
    assert any("outside any run folder" in p for p in scan_outputs(tmp_path))


def test_scan_flags_incomplete_real_record(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / RUN_RECORD).write_text(json.dumps({"run_id": "run", "result_type": "real_experiment"}))
    probs = scan_outputs(tmp_path)
    assert any("missing field" in p for p in probs)


def test_result_type_is_restricted():
    with pytest.raises(ValueError):
        RunRecord(run_id="x", result_type="paper_result", config={}, seeds=[])
    r = RunRecord(run_id="x", result_type="synthetic_smoke_test", config={}, seeds=[0])
    assert r.label == SYNTHETIC_LABEL


def test_exporter_refuses_synthetic_and_unfinished_runs(tmp_path):
    syn = tmp_path / "syn"
    syn.mkdir()
    r = RunRecord(run_id="syn", result_type="synthetic_smoke_test", config={"rq": "rq2"}, seeds=[0])
    r.finish([])
    r.write(syn)
    with pytest.raises(ExportRefused, match="synthetic_smoke_test"):
        check_exportable(syn)
    unf = tmp_path / "unf"
    unf.mkdir()
    RunRecord(run_id="unf", result_type="real_experiment", config={"rq": "rq2"}, seeds=[0]).write(unf)
    with pytest.raises(ExportRefused, match="did not finish"):
        check_exportable(unf)
    part = tmp_path / "part"
    part.mkdir()
    rp = RunRecord(run_id="part", result_type="real_experiment", config={"rq": "rq2"}, seeds=[0],
                   solver_settings={"stages_completed": ["prepare"]})
    rp.finish([])
    rp.write(part)
    with pytest.raises(ExportRefused, match="evaluate stage"):
        export_runs([part], tmp_path / "paper")
    assert not (tmp_path / "paper").exists()


# Numbers that appear in the draft's tables and text as results (Table 4, abstract, Fig. 7
# placeholder). None may appear as a literal in code or configs.
DRAFT_RESULTS = ["4095.9", "4095.88", "510.6", "510.599", "88.1", "88.1271", "413.987", "5273", "5,273", "9865",
                 "1935.7", "0.0483885", "0.0250006"]
PLACEHOLDER_ROWS = ["0.5,0.15,0.3", "1.0,0.3,1.3", "1.25,0.9,1.7"]


def _code_files(repo: Path):
    for top in ("src", "configs", "scripts"):
        yield from (p for p in (repo / top).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".sh"))


def test_no_draft_result_hard_coded(repo):
    for p in _code_files(repo):
        text = p.read_text()
        for num in DRAFT_RESULTS + PLACEHOLDER_ROWS:
            assert not re.search(rf"(?<![\d.]){re.escape(num)}(?![\d])", text), f"{num} hard-coded in {p}"


def test_no_placeholder_file_is_read_by_code(repo):
    for p in _code_files(repo):
        assert "results/placeholder" not in p.read_text().replace("results/placeholder/rq4_adaptive.csv``", ""), p
