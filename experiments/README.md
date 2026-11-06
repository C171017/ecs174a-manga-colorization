# Published experiment records

The `experiment-results` Git branch holds `experiments/exports/<MLflow run ID>/` bundles, the current snapshot pointer, and selected content-addressed sample images. The development branch holds the code and documentation. Use the publisher rather than committing a local MLflow database or model weights.

No real colorization training results are included in the initial integration. Local QA uses ignored directories and explicit test labels. Hardware benchmarks remain separate MLflow diagnostics.

See `docs/TRACKING.md` for publishing, provenance requirements, and verification. The hosted bootstrap adds the actual architecture description without any training-quality claims.
