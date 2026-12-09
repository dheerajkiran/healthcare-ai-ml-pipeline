# Data and feature dictionary

The instructor provides two scenarios, original and corrected. Each contains the same three table schemas, with 5,000 patients and 25,000 rows each for visits and billing. They are synthetic teaching data. Amounts are presented in Indian rupees in the lectures.

## patients.csv

| Column | Role | Meaning |
|---|---|---|
| patient_id | Integer identifier | Unique patient key, joined to visits |
| age | Numeric | Age at registration |
| gender | Category | Supplied M/F category |
| city | Category | Patient city |
| insurance_provider | Category | SecureLife, HealthPlus, CareOne, MediCareX |
| chronic_flag | Binary | 1 indicates a chronic condition in this teaching dataset |
| registration_date | Date | First registration; formats vary between supplied scenarios |

## visits.csv

| Column | Role | Meaning |
|---|---|---|
| visit_id | Integer identifier | Unique visit key, joined to billing |
| patient_id | Foreign-key identifier | Patient associated with the visit |
| visit_date | Date | Visit timestamp at date resolution |
| department | Category | Cardiology, Orthopedics, ICU, General, ER, Neurology |
| visit_type | Category | ER, OPD, or ICU |
| length_of_stay_hours | Numeric | Actual admission duration; final duration is unavailable at arrival |
| risk_score | Target A | Low, Medium, or High |
| doctor_id | Integer identifier | Attending doctor |

## billing.csv

| Column | Role | Meaning |
|---|---|---|
| bill_id | Integer identifier | Unique billing key |
| visit_id | Foreign-key identifier | Visit associated with the bill |
| billed_amount | Numeric | Amount charged |
| approved_amount | Nullable numeric | Insurer approval after processing; exclude before-outcome prediction |
| claim_status | Target B | Paid, Pending, or Rejected |
| payment_days | Nullable numeric | Recorded payment delay; exclude before-outcome prediction |
| billing_date | Date | Date of the bill |

## SQL model table

The model table joins `visits` to `patients` on `patient_id` and `billing` on `visit_id`. Duplicate join identifiers are omitted: patient columns (7), additional visit columns (7), and additional billing columns (6), giving 20 columns and one row per visit. Dates are ISO-normalized before chronological ordering.

The export contains both targets and post-outcome columns so they can be analyzed. Export membership does not make a column an admissible predictor.

## Enriched table

The seven course features are `days_since_registration`, `visit_frequency`, `avg_los_per_patient`, `provider_rejection_rate`, `visit_month`, `visit_dayofweek`, and `high_cost_visit_flag`. Their calculations and availability requirements appear in [implementation notes](IMPLEMENTATION_NOTES.md).

Three additional helpers bring the enriched table to 30 columns:

| Helper | Encoding | Purpose |
|---|---|---|
| risk_numeric | Low=0, Medium=1, High=2 | Exploratory correlation visualization |
| claim_numeric | Paid=0, Pending=1, Rejected=2 | Exploratory correlation visualization; ordering is arbitrary |
| is_rejected | Rejected=1, other statuses=0 | Aggregate rejection-rate analysis |

These helpers encode target information and must not be treated as predictor features.
