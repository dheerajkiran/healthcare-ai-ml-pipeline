# Phase-based publication history

The completed local project is organized into nine course-phase commits, followed by a publication documentation update. Shared setup accompanies the foundations, and final cross-phase documentation and verification accompany the delivery phase.

| Phase | Lectures | Commit | Commit content |
|---|---|---|---|
| 1 | 1–34 | [f1b2d8c](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/f1b2d8c6327211909797afeddb97bbf027177ca1) | Source data, SQL, EDA, quality checks, engineered features, and foundational notebooks |
| 2 | 35–44 | [770506b](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/770506b53453e70c29525e3ee9309dd566e9ee0f) | Risk models, temporal evaluation, preprocessing, and tuning |
| 3 | 45–52 | [5429430](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/5429430c295e41a3be883497adab9d1b80b8a7a7) | Claim models, evaluation, serialized-model export contracts |
| 4 | 53–67 | [ba6920e](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/ba6920e26e20d3c2a850261b95259edb188a316e) | MLflow tracking/registry, guarded promotion, modular training |
| 5 | 68–77 | [7ac36a4](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/7ac36a4c7fc56cb5259426be768ee3535ce2be1a) | DVC pointers, pipeline stages, remote/recovery verification |
| 6 | 78–91 | [4b79bb0](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/4b79bb0416743f66b327c5568b673e61589d6718) | Typed FastAPI prediction routes and Gradio forms |
| 7 | 92–98 | [7d646aa](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/7d646aae3941e17e4c40871c61e3275c49c9b916) | Prediction auditing, exact model identity, PSI drift monitoring |
| 8 | 99–107 | [b360311](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/b360311bd93a1a198e75171c4c0930013585886e) | Separate offline serving images, runtime locks, Docker Compose |
| 9 | 108–123 | [bd57ae4](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/commit/bd57ae4f71b930d691b58437e8739ed4f440f0e1) | CI/CD, S3/ECR/EKS configuration, local Kubernetes, final tests and documentation |

The final tree preserves all completed source, notebooks, generated reports, and recorded local verification. Model binaries and the engineered table remain DVC-managed. Their restoration requires a configured artifact remote or regeneration through the documented training/data commands.

AWS credentials, kubeconfig files, temporary environments, logs, DVC caches, and local MLflow state are excluded from Git. Publishing this repository does not create AWS resources or enable cloud delivery. Cloud deployment remains explicitly disabled until the required repository configuration and enablement are provided.

See [deployment guide](DEPLOYMENT.md), [lecture map](LECTURE_MAP.md), and [source attribution](../reference/ATTRIBUTION.md).

Published to the private GitHub repository on December 12, 2026 (America/Phoenix). The working tree and GitHub branch are checked for matching commits after push. Current workflow status is available in [GitHub Actions](https://github.com/dheerajkiran/healthcare-ai-ml-pipeline/actions).
