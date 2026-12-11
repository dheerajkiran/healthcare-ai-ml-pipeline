# Reference material

Instructor: **Rahul Sahay**. Course: **AI System Design & MLOps: From Raw Data to AWS Kubernetes**.

Code and data: <https://github.com/rahulsahay19/healthcare-ai-ml-pipeline/tree/3-eda-layer>, commit `62d86dbe2b8849fcfd22a7a032f4674252f229eb`.

The three notebooks under `instructor/notebooks/`, the instructor README and requirements, and six CSV datasets are preserved as references. Their original attribution remains with the instructor. The repository's README describes educational use as part of the course; this recreation does not add a permissive license to the source material.

The 123 transcripts and sixteen diagrams were supplied in the user's parent workspace. The ZIP is preserved there; its first 123 text entries are extracted here. The SHA-256 manifest records the copied source files.

The notebooks under the project's main `notebooks/` directory adapt the instructor's SQL/EDA cells, add explanations, separate the two datasets, normalize dates, compute comparisons, and document limitations. `src/course.py` supplies the corresponding reusable workflow.

`instructor/notebooks/Phase3-Modeling.ipynb` is preserved unmodified from branch `4-modeling-layer`, commit `e217ec5b7cdc1cd0fab4967d5addd4f97157453c`. It contains non-executable explanatory text in a code cell; it is a reference, not part of the execution suite. Notebook 06 and `src/risk.py` recreate the model settings, document retrospective-feature leakage, add an arrival comparison, and replace default CV with expanding temporal folds. Claim modeling and model serialization are outside the lecture-44 scope.

`instructor/claims/Phase3-Modeling.ipynb` and `instructor/claims/feature_schema.json` are unmodified copies from branch `5-claims-modeling-layer`, commit `c550a89a48c91fb6833f1508dc412be5028fc8ed`. This separate path preserves the earlier modeling reference. Notebook 07 recreates lectures 45–52, adds a conservative submission comparison and a majority baseline, and verifies serialized pipelines before writing their final paths. The course's explicit choice of RF exports and 14/18 feature schema is preserved and qualified.

`instructor/mlflow/notebook/notebooks/Phase4_Mlflow.ipynb` is preserved from branch `6-ml-flow`, commit `6eddd50312d184e58200362541c60565e3369fea`. The five files under `instructor/mlflow/pipeline/src/` are preserved from `7-prod-version-mlflow`, commit `2e480205d40e9d91adc7223ffbc5bb3edd282f59`. Notebook 08 and the modular implementation adapt these references to current MLflow aliases, enforce the promotion branch, log actual model parameters/provenance, and fix mismatched payload hashing. Local demonstration aliases do not establish production readiness despite the lecture title.

`instructor/dvc/` preserves `dvc.yaml` and the training orchestrator from `8-dvc`, commit `f43c5d45474e290891a360b2ddbf001f08389280`. `instructor/serving/` preserves the API and UI source from `9-fast-api`, commit `4aa22070c2ea50cb9fe207e75a38fe7c3d4db0b6`. Notebooks 09/10 adapt the paths, make output ownership explicit, demonstrate non-destructive isolated recovery, cache verified models at startup, return actual numeric probabilities, and enforce a shared UI/API response contract. Archived instructor directories are excluded from DVC's active pipeline discovery; their bytes/checksums remain preserved.

`instructor/monitoring/` preserves ten API/monitoring source files from `10-monitoring`, commit `ff5177e3ed8508c8b86d6b28e1d85f08004f0f08`. Notebook 11 recreates lectures 92–98 with exact cached registry versions, background audit, canonical hashes, matching training-only baselines, and separate fixed-bin telemetry. The supplied PSI/feedback/logging diagrams are copied under `docs/images/` and included in the checksum manifest. The hash-only logging limitation and arbitrary baseline in the instructor demonstration are explicitly corrected. No source material is relicensed.

`instructor/docker/` preserves the final container examples from `11-docker`, commit `0ed203eace8a2ec022909060ef0fe20da84755ae`. `instructor/delivery/` preserves the CI/CD, Kubernetes, and test examples from `12-github-actions`, commit `add7cdb74b7525d9f8394b3de6de518638cc9183`. Notebooks 12/13 adapt these to Python 3.12, the verified local artifact contract, separate dependency locks, exact tested-commit/digest delivery, scoped OIDC, local Kubernetes, and honest local/cloud verification boundaries. All sixteen user-supplied image/SVG diagrams are preserved under `docs/images/`. Original references retain their attribution and are not relicensed.
