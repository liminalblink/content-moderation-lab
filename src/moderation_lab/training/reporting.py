from __future__ import annotations

import json
from pathlib import Path


def write_report(
    output_dir: Path,
    labels: list[int],
    predictions: list[int],
    probabilities: list[list[float]],
    metrics: dict[str, float],
) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        classification_report,
        confusion_matrix,
        roc_curve,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    (output_dir / "metrics.json").write_text(json.dumps({"trainer": metrics, "classification": report}, indent=2), encoding="utf-8")
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(labels, predictions)).plot(ax=axis, colorbar=False)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion-matrix.png", dpi=160)
    plt.close(figure)
    if len(set(labels)) == 2 and probabilities:
        scores = [row[1] for row in probabilities]
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
        figure, axis = plt.subplots(figsize=(6, 5))
        axis.plot(false_positive_rate, true_positive_rate, label="classifier")
        axis.plot([0, 1], [0, 1], linestyle="--", label="baseline")
        axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / "roc-curve.png", dpi=160)
        plt.close(figure)