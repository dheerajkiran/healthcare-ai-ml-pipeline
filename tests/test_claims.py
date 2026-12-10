"""Billing-time evaluation and serialized model/schema contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import artifacts, claims, risk

ROOT = Path(__file__).resolve().parents[1]


def sample_claims():
    rows = []
    for index, (visit, bill) in enumerate([
        ("2025-01-01", "2025-02-10"), ("2025-01-01", "2025-01-02"),
        ("2025-01-02", "2025-01-03"), ("2025-01-03", "2025-01-04"),
        ("2025-01-04", "2025-01-04"),
    ], 1):
        row = {feature: 1 for feature in claims.LECTURE_FEATURES}
        row.update(visit_id=index, bill_id=index, patient_id=10, visit_date=visit,
                   billing_date=bill, registration_date="2024-12-01", claim_status="Paid",
                   gender="F", city="Phoenix", insurance_provider="A", department="General",
                   visit_type="OPD", risk_score="Low")
        rows.append(row)
    return pd.DataFrame(rows)


def test_submission_inputs_exclude_outcomes_and_future_visit_information():
    source = sample_claims()
    prepared, features = claims.prepare_data(source, "submission")
    assert len(features) == 14
    assert not {"claim_status", "approved_amount", "payment_days", "provider_rejection_rate",
                "avg_los_per_patient", "length_of_stay_hours", "high_cost_visit_flag"} & set(features)
    assert prepared.set_index("visit_id").visit_frequency.to_dict() == {1: 0, 2: 0, 3: 2, 4: 3, 5: 4}
    extra = source.iloc[[-1]].assign(visit_id=99, bill_id=99, visit_date="2026-01-01", billing_date="2026-01-02", claim_status="Rejected")
    future, _ = claims.prepare_data(pd.concat([source, extra], ignore_index=True), "submission")
    pd.testing.assert_frame_equal(prepared[features], future.iloc[:-1][features])
    # Even future outcomes and target-derived diagnostic columns cannot change inputs.
    changed = source.assign(claim_status="Rejected", approved_amount=999, payment_days=999,
                            provider_rejection_rate=1.0, avg_los_per_patient=999, high_cost_visit_flag=0)
    changed_inputs, _ = claims.prepare_data(changed, "submission")
    pd.testing.assert_frame_equal(prepared[features], changed_inputs[features])
    source.loc[0, "claim_status"] = None
    unlabeled, _ = claims.prepare_data(source, "submission")
    assert unlabeled.loc[unlabeled.visit_id.eq(3), "visit_frequency"].item() == 2
    source.loc[2, "billing_date"] = "2024-01-01"
    with pytest.raises(ValueError, match="registration <= visit <= billing"):
        claims.prepare_data(source, "submission")


def test_claim_split_uses_billing_date_instead_of_visit_date():
    frame, _ = claims.prepare_data(sample_claims(), "lecture")
    train, test = claims.split_data(frame)
    assert test.visit_id.tolist() == [1]  # oldest visit, latest bill
    assert train.billing_date.max() < test.billing_date.min()
    assert not set(train.bill_id) & set(test.bill_id)
    # The complete cutoff billing day must go into the test partition.
    same_day = frame.assign(billing_date=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-04"]))
    _, last_day = claims.split_data(same_day)
    assert len(last_day) == 2


def test_claim_preprocessing_is_train_only_and_risk_is_categorical():
    train = pd.DataFrame({"billed_amount": [10., 30., np.nan], "risk_score": ["Low", "Low", np.nan]})
    test = pd.DataFrame({"billed_amount": [np.nan], "risk_score": ["NeverSeen"]})
    processor = claims.make_preprocessor(list(train.columns)).fit(train)
    output = processor.transform(test)
    assert output[0, 0] == 20
    assert np.isfinite(output).all()
    assert processor.named_transformers_["cat"].named_steps["onehot"].categories_[0].tolist() == ["Low"]
    models = claims.make_models(claims.LECTURE_FEATURES)
    assert len({id(model.named_steps["preprocessor"]) for model in models.values()}) == 4


@pytest.mark.parametrize("protocol", ["lecture", "submission"])
def test_saved_claim_scores_recompute_from_predictions_and_billing_split(protocol):
    directory = ROOT / "outputs/claims" / protocol
    summary = pd.read_csv(directory / "model_comparison.csv")
    split = pd.read_csv(directory / "split_membership.csv", parse_dates=["billing_date"])
    train, test = split[split.split.eq("train")], split[split.split.eq("test")]
    assert len(split) == 25000 and split.bill_id.is_unique and split.visit_id.is_unique
    assert train.billing_date.max() < test.billing_date.min()
    assert set(summary.model) == {"majority_baseline", "logistic_regression", "random_forest", "xgboost"}
    distributions = pd.read_csv(directory / "class_distribution.csv")
    assert distributions[distributions.split.eq("all")]["count"].sum() == 25000
    for row in summary.itertuples():
        pred = pd.read_csv(directory / f"{row.model}_predictions.csv")
        assert pred.bill_id.tolist() == test.bill_id.tolist()
        assert pred.claim_status.tolist() == test.claim_status.tolist()
        assert row.test_accuracy == pytest.approx(accuracy_score(pred.claim_status, pred.prediction))
        assert row.test_macro_f1 == pytest.approx(f1_score(pred.claim_status, pred.prediction, average="macro"))
        matrix = pd.read_csv(directory / f"{row.model}_confusion_matrix.csv", index_col=0)
        np.testing.assert_array_equal(matrix, confusion_matrix(pred.claim_status, pred.prediction, labels=claims.LABELS))
        assert row.rejected_predicted_paid == matrix.loc["Rejected", "Paid"]
        assert row.rejected_recall == pytest.approx(matrix.loc["Rejected", "Rejected"] / matrix.loc["Rejected"].sum())


def test_exported_pipeline_contracts_hashes_and_all_holdout_predictions():
    schema = json.loads((ROOT / "outputs/feature_schema.json").read_text())
    manifest = json.loads((ROOT / "outputs/model_artifacts.json").read_text())
    assert schema["risk_model_features"] == risk.LECTURE_FEATURES
    assert schema["claim_model_features"] == claims.LECTURE_FEATURES
    assert schema["risk_time_column"] == "visit_date"
    assert schema["claim_time_column"] == "billing_date"
    assert manifest["schema_sha256"] == artifacts.sha256(ROOT / manifest["schema"])
    source = pd.read_csv(ROOT / "outputs/corrected/model_table_engineered.csv")
    assert schema["source_table_sha256"] == artifacts.sha256(ROOT / "outputs/corrected/model_table_engineered.csv")
    for task, module in (("risk", risk), ("claim", claims)):
        info = schema["models"][task]
        check = manifest["models"][task]
        pipeline = joblib.load(ROOT / info["artifact"])
        frame, features = module.prepare_data(source, "lecture")
        train, test = risk.chronological_split(frame, time_column=info.get("time_column", schema[f"{task}_time_column"]))
        assert list(pipeline.feature_names_in_) == features == info["features"]
        assert pipeline.classes_.tolist() == info["output_classes"] == module.LABELS
        assert pipeline.named_steps["classifier"].__class__.__name__ == "RandomForestClassifier"
        assert check["predictions_equal"] and check["rows_checked"] == len(test)
        assert check["sha256"] == artifacts.sha256(ROOT / check["path"])
        assert info["train_rows"] == len(train)
        results = ROOT / "outputs" / ("risk" if task == "risk" else "claims") / "lecture"
        saved = pd.read_csv(results / "random_forest_predictions.csv")
        assert pipeline.predict(test[features]).tolist() == saved.prediction.tolist()
        # The saved imputer must still reflect TRAIN medians, not the whole source.
        medians = train[info["numeric_features"]].median().to_numpy()
        np.testing.assert_allclose(pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_, medians)


def test_both_artifacts_load_and_predict_in_a_fresh_process_without_training():
    script = '''import json, joblib, pandas as pd
from pathlib import Path
root=Path.cwd()
schema=json.loads((root/'outputs/feature_schema.json').read_text())
source=pd.read_csv(root/'outputs/corrected/model_table_engineered.csv')
for task in ('risk', 'claim'):
    pipeline=joblib.load(root/schema['models'][task]['artifact'])
    result=pipeline.predict(source[schema[f'{task}_model_features']].head(3))
    assert len(result)==3
    assert set(result).issubset(schema['models'][task]['output_classes'])
print('Both exported pipelines predict without training.')'''
    completed = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=os.environ,
                               text=True, capture_output=True, check=True, timeout=120)
    assert "predict without training" in completed.stdout
