"""Two forms, one API contract; explicit local/container host and backend settings."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import requests
from pydantic import ValidationError

from api.schemas.claim_schema import CLAIM_EXAMPLE, ClaimPredictionRequest
from api.schemas.response import PredictionResponse
from api.schemas.risk_schema import RISK_EXAMPLE, RiskPredictionRequest

FASTAPI_BASE_URL = os.environ.get("FASTAPI_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
RISK_FIELDS = list(RiskPredictionRequest.model_fields)
# Match the course's serialized feature ordering for a readable form.
CLAIM_FIELDS = RISK_FIELDS[:9] + ["risk_score", "billed_amount"] + RISK_FIELDS[9:12] + ["provider_rejection_rate"] + RISK_FIELDS[12:] + ["high_cost_visit_flag"]
LABELS = {
    "age": "Age", "gender": "Gender", "city": "City", "insurance_provider": "Insurance provider",
    "chronic_flag": "Chronic condition", "department": "Department", "visit_type": "Visit type",
    "doctor_id": "Doctor ID", "length_of_stay_hours": "Length of stay (hours)",
    "days_since_registration": "Days since registration", "visit_frequency": "Visit frequency",
    "avg_los_per_patient": "Average patient stay (hours)", "visit_month": "Visit month",
    "visit_dayofweek": "Visit weekday (Monday = 0)", "risk_score": "Recorded risk score",
    "billed_amount": "Billed amount", "provider_rejection_rate": "Provider rejection rate",
    "high_cost_visit_flag": "High-cost visit",
}
INTEGER_FIELDS = {"age", "chronic_flag", "doctor_id", "days_since_registration", "visit_frequency", "visit_month", "visit_dayofweek", "high_cost_visit_flag"}


def request_prediction(task, payload, base_url=FASTAPI_BASE_URL):
    request_type = RiskPredictionRequest if task == "risk" else ClaimPredictionRequest
    try:
        clean = request_type.model_validate(payload).model_dump()
    except ValidationError as error:
        first = error.errors()[0]
        raise ValueError(f"Check {LABELS.get(str(first['loc'][0]), str(first['loc'][0]))}: {first['msg']}") from error
    try:
        response = requests.post(f"{base_url.rstrip('/')}/predict/{task}", json=clean, timeout=(3, 20))
    except requests.Timeout as error:
        raise ValueError("The prediction service took too long. Please try again.") from error
    except requests.ConnectionError as error:
        raise ValueError("The prediction service is unavailable. Please try again when it is running.") from error
    if response.status_code == 422:
        raise ValueError("The prediction service rejected an input value. Check the form and try again.")
    if response.status_code >= 400:
        raise ValueError("The prediction service could not complete the request. Please try again later.")
    try:
        return PredictionResponse.model_validate(response.json()).model_dump()
    except (ValidationError, ValueError) as error:
        raise ValueError("The prediction service returned an unexpected response.") from error


def submit_form(task, *values):
    fields = RISK_FIELDS if task == "risk" else CLAIM_FIELDS
    if len(values) != len(fields):
        raise ValueError("The form does not match the prediction request")
    result = request_prediction(task, dict(zip(fields, values)))
    confidence = f"{result['confidence']:.1%}" if result["confidence"] is not None else "Not provided"
    return result["prediction"], result["probabilities"] or {}, confidence, result["model_version"]


def predict_risk_ui(*values):
    try:
        return submit_form("risk", *values)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def predict_claim_ui(*values):
    try:
        return submit_form("claim", *values)
    except ValueError as error:
        raise gr.Error(str(error)) from error


def component(field, example):
    label, value = LABELS[field], example[field]
    choices = {"gender": ["M", "F"], "chronic_flag": [0, 1], "high_cost_visit_flag": [0, 1],
               "risk_score": ["Low", "Medium", "High"]}
    if field in choices:
        return gr.Dropdown(choices[field], label=label, value=value)
    if isinstance(value, str):
        return gr.Textbox(label=label, value=value)
    maximum = {"age": 120, "visit_month": 12, "visit_dayofweek": 6, "provider_rejection_rate": 1}.get(field)
    minimum = 1 if field == "visit_month" else 0
    return gr.Number(label=label, value=value, precision=0 if field in INTEGER_FIELDS else None,
                     minimum=minimum, maximum=maximum)


def build_demo():
    with gr.Blocks(title="Healthcare Model Lab", analytics_enabled=False) as demo:
        gr.Markdown("# Healthcare Model Lab\nExplore visit-risk and claim-outcome predictions.")
        gr.Markdown("**Course demonstration · synthetic data.** These models use retrospective features; results are for learning.")
        for task, title, fields, example, function in (
            ("risk", "Visit risk", RISK_FIELDS, RISK_EXAMPLE, predict_risk_ui),
            ("claim", "Claim outcome", CLAIM_FIELDS, CLAIM_EXAMPLE, predict_claim_ui),
        ):
            with gr.Tab(title):
                with gr.Row():
                    with gr.Column(scale=3):
                        inputs = {}
                        groups = [
                            ("Patient", ["age", "gender", "city", "insurance_provider", "chronic_flag"]),
                            ("Visit", ["department", "visit_type", "doctor_id", "length_of_stay_hours", "visit_month", "visit_dayofweek"]),
                            ("Patient history", ["days_since_registration", "visit_frequency", "avg_los_per_patient"]),
                        ]
                        if task == "claim":
                            groups.append(("Claim details", ["risk_score", "billed_amount", "provider_rejection_rate", "high_cost_visit_flag"]))
                        for heading, names in groups:
                            gr.Markdown(f"### {heading}")
                            for index in range(0, len(names), 3):
                                with gr.Row():
                                    for field in names[index:index + 3]:
                                        inputs[field] = component(field, example)
                        button = gr.Button("Predict risk" if task == "risk" else "Predict claim", variant="primary")
                    with gr.Column(scale=2):
                        gr.Markdown("### Prediction")
                        prediction = gr.Textbox(label="Predicted outcome", interactive=False)
                        probabilities = gr.Label(label="Class probabilities", num_top_classes=3)
                        confidence = gr.Textbox(label="Probability of predicted class", interactive=False)
                        gr.Markdown("Probability estimates are not calibrated guarantees.")
                        with gr.Accordion("Model snapshot", open=False):
                            model_version = gr.Textbox(label="Snapshot ID", interactive=False)
                button.click(function, inputs=[inputs[field] for field in fields],
                             outputs=[prediction, probabilities, confidence, model_version], api_name=f"predict_{task}")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
                        share=False, theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"))
