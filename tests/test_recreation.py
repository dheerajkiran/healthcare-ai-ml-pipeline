"""Regression checks for source preservation and the recreated data contracts."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import nbformat
import pandas as pd
import pytest
from src.course import parse_dates


def test_copied_source_integrity():
    manifest = json.loads((ROOT / "reference/source_manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_mixed_dates_sort_chronologically_and_invalid_dates_are_rejected():
    data = pd.DataFrame({"visit_date": ["10/16/2025", "2025-02-03", "5/6/2025"]})
    parsed = parse_dates(data)
    assert parsed.visit_date.sort_values().dt.strftime("%Y-%m-%d").tolist() == ["2025-02-03", "2025-05-06", "2025-10-16"]
    with pytest.raises(ValueError, match="unparseable"):
        parse_dates(pd.DataFrame({"visit_date": ["not-a-date"]}))


@pytest.mark.parametrize("dataset", ["original", "corrected"])
def test_export_retains_exactly_one_row_per_source_visit(dataset):
    output = ROOT / "outputs" / dataset
    base = pd.read_csv(output / "model_table.csv")
    enriched = pd.read_csv(output / "model_table_engineered.csv")
    source = ROOT / "data" / ("Corrected-Data" if dataset == "corrected" else "")
    visits = pd.read_csv(source / "visits.csv")
    assert base.shape == (25000, 20)
    assert enriched.shape == (25000, 30)
    assert base.visit_id.is_unique
    assert set(base.visit_id) == set(visits.visit_id) == set(enriched.visit_id)
    assert pd.to_datetime(base.visit_date).is_monotonic_increasing
    pd.testing.assert_frame_equal(base, enriched[base.columns], check_dtype=False)


def test_business_checks_distinguish_original_and_corrected_data():
    audits = {name: json.loads((ROOT / "outputs" / name / "data_quality.json").read_text())
              for name in ["original", "corrected"]}
    assert audits["original"]["paid_missing_approved_amount"] == 817
    assert audits["original"]["paid_missing_payment_days"] == 459
    for rule in ["visits_before_registration", "bills_before_visit"]:
        assert audits["original"][rule] > 10000
        assert audits["corrected"][rule] == 0
    for rule in ["paid_missing_approved_amount", "paid_missing_payment_days"]:
        assert audits["corrected"][rule] == 0


def test_demo_is_labeled_in_sample_and_retains_majority_baseline():
    summary = pd.read_csv(ROOT / "outputs/comparison/class_weight_comparison.csv")
    assert set(summary.evaluation) == {"in_sample_demonstration"}
    assert len(summary) == 6
    original = summary[summary.dataset.eq("original")].set_index("model")
    assert original.loc["majority_baseline", "accuracy"] == pytest.approx(12470 / 25000)
    assert original.loc["majority_baseline", "high_risk_recall"] == 0
    assert original.loc["balanced", "high_risk_recall"] > original.loc["unweighted", "high_risk_recall"]


def test_all_recreated_notebooks_executed_without_errors():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 14
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code" and cell.source.strip():
                assert cell.execution_count is not None, (path.name, cell.source[:60])
                assert all(output.output_type != "error" for output in cell.outputs), path.name
