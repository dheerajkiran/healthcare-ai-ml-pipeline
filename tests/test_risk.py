"""Temporal leakage, train-only transformation, and measured report contracts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import risk

ROOT = Path(__file__).resolve().parents[1]


def sample_visits():
    records = []
    for visit_id, date in enumerate(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"], 1):
        row = {feature: 1 for feature in risk.LECTURE_FEATURES}
        row.update(visit_id=visit_id, patient_id=10, visit_date=date,
                   registration_date="2024-12-01", risk_score="Low", length_of_stay_hours=24,
                   gender="F", city="Phoenix", insurance_provider="A", department="General", visit_type="OPD")
        records.append(row)
    return pd.DataFrame(records)


def test_arrival_history_excludes_same_day_and_future_and_outcomes():
    source = sample_visits()
    prepared, features = risk.prepare_data(source)
    assert len(features) == 12
    assert not {"length_of_stay_hours", "avg_los_per_patient", "provider_rejection_rate", "risk_score"} & set(features)
    assert prepared.visit_frequency.tolist() == [0, 0, 2, 3, 4]
    # Appending a future visit cannot change any earlier prediction input.
    extra = source.iloc[[-1]].assign(visit_id=99, visit_date="2026-01-01", length_of_stay_hours=9999, risk_score="High")
    changed, _ = risk.prepare_data(pd.concat([source, extra], ignore_index=True))
    pd.testing.assert_frame_equal(prepared[features], changed.iloc[:-1][features])
    # Prior unlabeled visits still count as observed utilization history.
    source.loc[0, "risk_score"] = None
    with_unlabeled, _ = risk.prepare_data(source)
    assert with_unlabeled.loc[with_unlabeled.visit_id.eq(3), "visit_frequency"].item() == 2
    source.loc[2, "registration_date"] = "2025-02-01"
    with pytest.raises(ValueError, match="registration before visit"):
        risk.prepare_data(source)


def test_outer_split_and_all_cv_folds_keep_dates_strictly_separate():
    dates = pd.date_range("2025-01-01", periods=20).repeat(3)
    df = pd.DataFrame({"visit_id": range(len(dates)), "visit_date": dates})
    train, test = risk.chronological_split(df.sample(frac=1, random_state=42))
    assert train.visit_date.max() < test.visit_date.min()
    assert not set(train.visit_id) & set(test.visit_id)
    assert set(train.visit_id) | set(test.visit_id) == set(df.visit_id)
    folds = risk.forward_folds(train.visit_date)
    for a, b in folds:
        assert train.iloc[a].visit_date.max() < train.iloc[b].visit_date.min()
        assert not set(a) & set(b)
    assert set(folds[0][0]).issubset(folds[1][0])
    with pytest.raises(ValueError, match="distinct visit dates"):
        risk.chronological_split(df.assign(visit_date=dates[0]))


def test_preprocessor_learns_only_train_and_ignores_unseen_categories():
    features = ["age", "city"]
    train = pd.DataFrame({"age": [10.0, 20.0, np.nan], "city": ["Phoenix", "Phoenix", np.nan]})
    test = pd.DataFrame({"age": [np.nan, 10000.0], "city": ["Unseen", "Phoenix"]})
    processor = risk.make_preprocessor(features).fit(train)
    transformed = processor.transform(test)
    np.testing.assert_allclose(processor.named_transformers_["num"].named_steps["imputer"].statistics_, [15])
    assert transformed[0, 0] == 15
    assert np.isfinite(transformed).all()
    assert "Unseen" not in processor.named_transformers_["cat"].named_steps["onehot"].categories_[0]
    models = risk.make_models(risk.ARRIVAL_FEATURES)
    assert len({id(model.named_steps["preprocessor"]) for model in models.values()}) == len(models)


@pytest.mark.parametrize("protocol", ["lecture", "arrival"])
def test_saved_metrics_recompute_from_visit_predictions_and_match_split(protocol):
    output = ROOT / "outputs/risk" / protocol
    summary = pd.read_csv(output / "model_comparison.csv")
    metadata = json.loads((output / "run_metadata.json").read_text())
    split = pd.read_csv(output / "split_membership.csv", parse_dates=["visit_date"])
    train, test = split[split.split.eq("train")], split[split.split.eq("test")]
    assert len(split) == 25000
    assert split.visit_id.is_unique
    assert train.visit_date.max() < test.visit_date.min()
    assert len(metadata["features"]) == (14 if protocol == "lecture" else 12)
    assert set(summary.model) == {"majority_baseline", "logistic_regression", "random_forest", "xgboost"} | (
        {"random_forest_tuned"} if protocol == "arrival" else set())
    for row in summary.itertuples():
        predictions = pd.read_csv(output / f"{row.model}_predictions.csv")
        assert predictions.visit_id.tolist() == test.visit_id.tolist()
        assert predictions.risk_score.tolist() == test.risk_score.tolist()
        assert row.test_accuracy == pytest.approx(accuracy_score(predictions.risk_score, predictions.prediction))
        assert row.test_macro_f1 == pytest.approx(f1_score(predictions.risk_score, predictions.prediction, average="macro"))
        matrix = pd.read_csv(output / f"{row.model}_confusion_matrix.csv", index_col=0)
        np.testing.assert_array_equal(matrix.to_numpy(), confusion_matrix(predictions.risk_score, predictions.prediction, labels=risk.LABELS))
        assert row.high_predicted_low == matrix.loc["High", "Low"]


def test_saved_search_uses_training_dates_only_and_all_candidates_succeeded():
    directory = ROOT / "outputs/risk/arrival"
    folds = pd.read_csv(directory / "cv_folds.csv")
    metadata = json.loads((directory / "run_metadata.json").read_text())
    assert len(folds) == 3
    assert (pd.to_datetime(folds.train_end) < pd.to_datetime(folds.validation_start)).all()
    assert (pd.to_datetime(folds.validation_end) < pd.Timestamp(metadata["test_period"][0])).all()
    candidates = pd.read_csv(directory / "tuning_results.csv")
    assert len(candidates) == 10
    assert candidates.mean_test_score.notna().all()
    assert metadata["tuning"]["best_cv_weighted_f1"] == pytest.approx(candidates.mean_test_score.max())
