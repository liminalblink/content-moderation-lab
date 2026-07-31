# Run Reporting

Each successful run creates `reports/runs/<run-id>/` with:

- `metrics.json`: trainer metrics and classification report.
- `confusion-matrix.png`: class-level error counts.
- `roc-curve.png`: binary-classification curve when the target is binary.
- `provenance.json`: full configuration, device facts, and label mapping.
- `model/`: exported checkpoint and tokenizer for approved internal review.

Treat this archive as the source of truth for promotion into a release repository. Do not publish a weight artifact without its matching provenance and dataset-license record.