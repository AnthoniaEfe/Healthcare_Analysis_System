"""
Model evaluation module for GPT-2 disease classifier.

Computes accuracy, precision, recall, F1 score, and confusion matrix.
Results are saved to evaluation_metrics.csv.
"""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class ClassificationEvaluator:
    """
    Evaluates disease classification predictions against ground truth.

    Computes per-class and macro-averaged metrics without sklearn.
    """

    def __init__(self, labels: List[str]) -> None:
        """
        Args:
            labels: Ordered list of all disease class names.
        """
        self.labels = sorted(set(labels))
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}

    def _build_confusion_matrix(
        self,
        y_true: List[str],
        y_pred: List[str],
    ) -> List[List[int]]:
        """
        Build confusion matrix manually.

        matrix[i][j] = count of samples with true label i predicted as j.
        """
        n = len(self.labels)
        matrix = [[0] * n for _ in range(n)]

        for true, pred in zip(y_true, y_pred):
            if true in self.label_to_idx and pred in self.label_to_idx:
                i = self.label_to_idx[true]
                j = self.label_to_idx[pred]
                matrix[i][j] += 1

        return matrix

    @staticmethod
    def _accuracy(y_true: List[str], y_pred: List[str]) -> float:
        """Compute overall classification accuracy."""
        if not y_true:
            return 0.0
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        return correct / len(y_true)

    def _per_class_metrics(
        self,
        confusion_matrix: List[List[int]],
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute precision, recall, and F1 for each class.

        Precision_i = TP_i / (TP_i + FP_i)
        Recall_i    = TP_i / (TP_i + FN_i)
        F1_i        = 2 * P_i * R_i / (P_i + R_i)
        """
        metrics: Dict[str, Dict[str, float]] = {}

        for idx, label in enumerate(self.labels):
            tp = confusion_matrix[idx][idx]
            fp = sum(confusion_matrix[r][idx] for r in range(len(self.labels)) if r != idx)
            fn = sum(confusion_matrix[idx][c] for c in range(len(self.labels)) if c != idx)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            metrics[label] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": tp + fn,
            }

        return metrics

    @staticmethod
    def _macro_average(per_class: Dict[str, Dict[str, float]], metric: str) -> float:
        """Compute macro-averaged metric across all classes."""
        values = [v[metric] for v in per_class.values()]
        return round(sum(values) / len(values), 4) if values else 0.0

    def evaluate(
        self,
        y_true: List[str],
        y_pred: List[str],
    ) -> Dict:
        """
        Run full evaluation and return metrics dictionary.

        Returns:
            {
                "accuracy": float,
                "macro_precision": float,
                "macro_recall": float,
                "macro_f1": float,
                "per_class": {label: {precision, recall, f1, support}},
                "confusion_matrix": [[int]],
                "labels": [str],
            }
        """
        confusion_matrix = self._build_confusion_matrix(y_true, y_pred)
        per_class = self._per_class_metrics(confusion_matrix)

        results = {
            "accuracy": round(self._accuracy(y_true, y_pred), 4),
            "macro_precision": self._macro_average(per_class, "precision"),
            "macro_recall": self._macro_average(per_class, "recall"),
            "macro_f1": self._macro_average(per_class, "f1"),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix,
            "labels": self.labels,
        }

        logger.info(
            "Evaluation: accuracy=%.4f, macro_f1=%.4f",
            results["accuracy"],
            results["macro_f1"],
        )
        return results

    def save_metrics(self, results: Dict, output_path: Path) -> None:
        """
        Save evaluation metrics to CSV.

        Writes overall metrics and per-class breakdown.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["metric", "value"])
            writer.writerow(["accuracy", results["accuracy"]])
            writer.writerow(["macro_precision", results["macro_precision"]])
            writer.writerow(["macro_recall", results["macro_recall"]])
            writer.writerow(["macro_f1", results["macro_f1"]])
            writer.writerow([])
            writer.writerow(["class", "precision", "recall", "f1", "support"])
            for label, metrics in results["per_class"].items():
                writer.writerow([
                    label,
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                    metrics["support"],
                ])

        logger.info("Saved evaluation metrics to %s", output_path)

    def save_predictions(
        self,
        texts: List[str],
        y_true: List[str],
        y_pred: List[str],
        confidences: List[float],
        output_path: Path,
    ) -> None:
        """Save individual predictions to disease_predictions.csv."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "symptoms_text", "true_label", "predicted_label",
                "confidence", "correct",
            ])
            for text, true, pred, conf in zip(texts, y_true, y_pred, confidences):
                writer.writerow([
                    text, true, pred, conf, true == pred,
                ])

        logger.info("Saved %d predictions to %s", len(texts), output_path)
