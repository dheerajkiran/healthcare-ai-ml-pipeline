# Phase-based publication history

The completed local project is organized into nine commits. Shared setup accompanies the foundations, and final cross-phase documentation and verification accompany the delivery phase.

| Phase | Lectures | Commit content |
|---|---|---|
| 1 | 1–34 | Source data, SQL, EDA, quality checks, engineered features, and foundational notebooks |
| 2 | 35–44 | Risk models, temporal evaluation, preprocessing, and tuning |
| 3 | 45–52 | Claim models, evaluation, serialized-model export contracts |
| 4 | 53–67 | MLflow tracking/registry, guarded promotion, modular training |
| 5 | 68–77 | DVC pointers, pipeline stages, remote/recovery verification |
| 6 | 78–91 | Typed FastAPI prediction routes and Gradio forms |
| 7 | 92–98 | Prediction auditing, exact model identity, PSI drift monitoring |
| 8 | 99–107 | Separate offline serving images, runtime locks, Docker Compose |
| 9 | 108–123 | CI/CD, S3/ECR/EKS configuration, local Kubernetes, final tests and documentation |

The final tree preserves all completed source, notebooks, generated reports, and recorded local verification. Model binaries and the engineered table remain DVC-managed. Their restoration requires a configured artifact remote or regeneration through the documented training/data commands.

AWS credentials, kubeconfig files, temporary environments, logs, DVC caches, and local MLflow state are excluded from Git. Publishing this repository does not create AWS resources or enable cloud delivery. Cloud deployment remains explicitly disabled until the required repository configuration and enablement are provided.

See [deployment guide](DEPLOYMENT.md), [lecture map](LECTURE_MAP.md), and [source attribution](../reference/ATTRIBUTION.md).
