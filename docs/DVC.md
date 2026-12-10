# DVC versioning and pipeline reproduction through lecture 77

Notebook 09 covers lectures 68–77. Git stores source and small DVC metadata; DVC stores data/model content in its cache and configured remote. The workspace initially had no Git repository, so the setup created a local Git repository and DVC metadata. No Git commit, remote Git repository, GitHub push, or cloud storage was created. The original source CSVs remain byte-for-byte unchanged.

## Setup and ownership

Install the locked environment, then run `.venv/bin/python scripts/setup_dvc.py` for initial setup. It disables DVC analytics, selects copy-mode cache links, puts disposable site/index caches in the writable runtime directory, and configures a sibling `healthcare-dvc-storage/` directory as the `localstore` remote. This reproduces the local-folder remote in lecture 72. S3 credentials and bucket configuration are later-course work.

The input is `outputs/corrected/model_table_engineered.csv`, preserving earlier scenario/output separation. Its `.dvc` pointer records an MD5 content identifier, byte size, and relative path. The two lecture-52 Joblib exports have individual `.dvc` pointers. These large files are ignored by Git; their pointer metadata can be committed with code. The working cache is under `.dvc/cache/`, while the remote is a separate local directory. It demonstrates push/pull mechanics and is not an independent off-machine backup.

The initial setup also performed `dvc add models` and saved that generated metadata to `outputs/dvc/models_snapshot_example.txt`. Then `dvc remove models.dvc` removed only the directory pointer, preserving the model files. Final ownership belongs to the individual export pointers and training stages. A standalone directory output cannot overlap a pipeline's file outputs. Pre-existing extra model copies were preserved rather than deleted.

`.dvcignore` excludes generated Python bytecode, virtual/runtime environments, logs, MLflow artifacts, and archived instructor sources. The last exclusion prevents the reference `dvc.yaml` from being discovered as another active pipeline. Those references remain available to Git/source-integrity checks.

## Pipeline structure

`prepare_schema` owns `outputs/dvc/feature_schema.json`, containing the ordered 14/18-feature contract and full pipeline configurations. Both model stages depend on this contract, the input table, relevant source files, and the dependency lockfile. Each model stage owns only its own complete Joblib pipeline, metrics JSON, and run receipt. Shared schema ownership is explicit; the earlier lecture-52 schema stays a dependency and is preserved.

The commands in `dvc.yaml` use the project `.venv/bin/python`, so they do not accidentally pick an unrelated system interpreter. `scripts/dvc_pipeline.py` delegates actual training/evaluation/tracking to the existing modular MLflow workflow. Risk still passes the course gate; the weaker claim model remains staged. `dvc.lock` records the executed commands and dependency/output hashes.

Metrics include accuracy, weighted/macro F1, target recall, training accuracy, and majority-baseline accuracy. The run receipt links the model/data/contract hashes to the originating MLflow run/version and its promotion result. These receipts are cached with the model. Timestamp/run/version side effects can differ when a stage is forced to run again; deterministic model settings alone do not guarantee byte-identical infrastructure state.

The SQLite registry, live registry aliases, and append-only prediction logs are not declared as shared DVC outputs. They remain MLflow/runtime side effects. Restoring a cached model does not re-register it or replay its historical promotion. This distinction is essential when combining cache-based reproduction with a mutable model registry.

## Reproduction and verification

Run from the project root:

```bash
.venv/bin/python -m dvc repro
.venv/bin/python -m dvc dag
.venv/bin/python -m dvc status
.venv/bin/python -m dvc metrics show
.venv/bin/python scripts/verify_dvc.py
```

Unchanged stages are skipped and do not produce new MLflow versions. A changed dependency or output is detected. To intentionally retrain rather than restore cached results, use the appropriate DVC force/run-cache options and expect new registry history. DVC can restore previous cached outputs, so an unchanged repro does not prove every command was freshly executed. [DVC pipeline execution and caching](https://doc.dvc.org/user-guide/pipelines/running-pipelines).

The verification pushes tracked assets to the local remote, creates a fresh temporary Git/DVC checkout with no content cache, copies only metadata/lockfiles, pulls the assets, and compares SHA-256 hashes against the working project. It restores ten assets: the input dataset, two legacy exports, the shared contract, two complete pipelines, two task receipts, and two metrics files. No original model, input file, or working cache is deleted to demonstrate recovery. The temporary verification checkout is removed after comparison.

`outputs/dvc/verification.json` records the comparisons, clean status, and skipped unchanged reproduction. Tests also compare pointer/lockfile hashes against actual file bytes and ensure stage outputs are disjoint. Notebook 09 refreshes current dataset/export pointers after the preceding modeling notebooks rerun, reproduces stage outputs, and then verifies remote recovery.

Commit code, `.dvc` pointers/configuration, `dvc.yaml`, and `dvc.lock` when ready; push large content with DVC separately. This setup has not fabricated a Git commit history. The local remote path is specific to this workspace and should be configured for another machine. [DVC pipeline definition and output ownership](https://doc.dvc.org/user-guide/pipelines/defining-pipelines).
