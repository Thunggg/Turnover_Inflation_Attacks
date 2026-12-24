"""The traceability file uses the allowed statuses and points at files and tests that exist."""

import csv
import glob

ALLOWED = {"implemented", "implemented_with_synthetic_demo", "adapter_stub_waiting_for_external_dependency",
           "not_implemented_requires_manual_data", "paper_inconsistency_detected", "intentionally_out_of_scope"}
COLUMNS = ["paper_section", "page_or_algorithm_or_equation", "paper_object", "implementation_file",
           "class_or_function_name", "test_file", "implementation_status", "notes"]


def test_traceability_rows(repo):
    with open(repo / "audits/paper_to_code_traceability.csv", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        rows = list(reader)
    assert len(rows) > 50
    for r in rows:
        assert r["implementation_status"] in ALLOWED, r
        for key in ("implementation_file", "test_file"):
            for item in filter(None, (x.strip() for x in r[key].split(";"))):
                assert glob.glob(str(repo / item)), f"{key} {item!r} does not exist"
        if r["implementation_status"] in ("implemented", "implemented_with_synthetic_demo"):
            assert r["implementation_file"] and r["test_file"], r["paper_object"]
