"""
Visualization module for the Healthcare Analysis System.

Generates charts for disease distribution, pattern mining results,
clustering outcomes, and GPT-2 classification performance.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script use
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent visual style
sns.set_theme(style="whitegrid", palette="muted")
FIGURE_DPI = 150


class HealthcareVisualizer:
    """
    Produces publication-quality charts for all analysis components.

    All figures are saved as PNG files to the outputs/ directory.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """Save figure and close to free memory."""
        path = self.output_dir / filename
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved chart: %s", path)
        return path

    # ------------------------------------------------------------------
    # 1. Disease distribution
    # ------------------------------------------------------------------
    def plot_disease_distribution(
        self,
        disease_counts: Dict[str, int],
        filename: str = "disease_distribution.png",
    ) -> Path:
        """
        Bar chart of patient counts per disease class.
        """
        diseases = list(disease_counts.keys())
        counts = list(disease_counts.values())

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(diseases, counts, color=sns.color_palette("husl", len(diseases)))
        ax.set_title("Disease Distribution in Patient Dataset", fontsize=14, fontweight="bold")
        ax.set_xlabel("Disease")
        ax.set_ylabel("Number of Patients")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(count),
                ha="center", va="bottom", fontsize=9,
            )

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 2. Top symptom frequencies
    # ------------------------------------------------------------------
    def plot_symptom_frequencies(
        self,
        symptom_counts: Dict[str, int],
        top_n: int = 15,
        filename: str = "symptom_frequencies.png",
    ) -> Path:
        """
        Horizontal bar chart of the most common symptoms.
        """
        sorted_items = sorted(
            symptom_counts.items(), key=lambda x: (-x[1], x[0])
        )[:top_n]
        symptoms = [_format_symptom(s) for s, _ in sorted_items]
        counts = [c for _, c in sorted_items]

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(symptoms[::-1], counts[::-1], color=sns.color_palette("Blues_d", len(symptoms)))
        ax.set_title(f"Top {top_n} Symptom Frequencies", fontsize=14, fontweight="bold")
        ax.set_xlabel("Number of Patients")
        ax.set_ylabel("Symptom")

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 3. Frequent symptom patterns
    # ------------------------------------------------------------------
    def plot_frequent_patterns(
        self,
        patterns: List[tuple],  # List of (support, [items])
        top_n: int = 15,
        filename: str = "frequent_patterns.png",
    ) -> Path:
        """
        Bar chart of top frequent symptom combinations by support.
        """
        top_patterns = patterns[:top_n]
        labels = [" + ".join(_format_symptom(i) for i in items) for _, items in top_patterns]
        supports = [s for s, _ in top_patterns]

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(labels[::-1], supports[::-1], color=sns.color_palette("Greens_d", len(labels)))
        ax.set_title(f"Top {top_n} Frequent Symptom Patterns (FP-Growth)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Support Count")
        ax.set_ylabel("Symptom Pattern")

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 4. Cluster assignments
    # ------------------------------------------------------------------
    def plot_cluster_assignments(
        self,
        assignments: List[int],
        cluster_labels: Dict[int, str],
        filename: str = "cluster_assignments.png",
    ) -> Path:
        """
        Pie chart showing proportion of patients in each cluster.
        """
        from collections import Counter
        counts = Counter(assignments)
        labels = [cluster_labels.get(k, f"Cluster {k}") for k in sorted(counts.keys())]
        sizes = [counts[k] for k in sorted(counts.keys())]

        fig, ax = plt.subplots(figsize=(9, 9))
        ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=sns.color_palette("Set2", len(labels)),
        )
        ax.set_title("Patient Cluster Assignments (K-Means)", fontsize=14, fontweight="bold")

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 5. Cluster size distribution
    # ------------------------------------------------------------------
    def plot_cluster_sizes(
        self,
        cluster_sizes: Dict[int, int],
        cluster_labels: Dict[int, str],
        filename: str = "cluster_size_distribution.png",
    ) -> Path:
        """
        Bar chart of patient count per cluster.
        """
        ids = sorted(cluster_sizes.keys())
        labels = [cluster_labels.get(i, f"Cluster {i}") for i in ids]
        sizes = [cluster_sizes[i] for i in ids]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(labels, sizes, color=sns.color_palette("Set2", len(ids)))
        ax.set_title("Cluster Size Distribution", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of Patients")
        ax.tick_params(axis="x", rotation=30)
        plt.setp(ax.get_xticklabels(), ha="right")

        for bar, size in zip(bars, sizes):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(size),
                ha="center", va="bottom",
            )

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 6. GPT-2 confusion matrix
    # ------------------------------------------------------------------
    def plot_confusion_matrix(
        self,
        confusion_matrix: List[List[int]],
        labels: List[str],
        filename: str = "confusion_matrix.png",
    ) -> Path:
        """
        Heatmap of the GPT-2 classification confusion matrix.
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title("GPT-2 Disease Classification — Confusion Matrix", fontsize=14, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)

        return self._save(fig, filename)

    # ------------------------------------------------------------------
    # 7. Disease prediction results
    # ------------------------------------------------------------------
    def plot_prediction_results(
        self,
        per_class_metrics: Dict[str, Dict[str, float]],
        filename: str = "prediction_results.png",
    ) -> Path:
        """
        Grouped bar chart of precision, recall, and F1 per disease class.
        """
        classes = list(per_class_metrics.keys())
        precision = [per_class_metrics[c]["precision"] for c in classes]
        recall = [per_class_metrics[c]["recall"] for c in classes]
        f1 = [per_class_metrics[c]["f1"] for c in classes]

        x = range(len(classes))
        width = 0.25

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.bar([i - width for i in x], precision, width, label="Precision", color="#4C72B0")
        ax.bar(x, recall, width, label="Recall", color="#55A868")
        ax.bar([i + width for i in x], f1, width, label="F1 Score", color="#C44E52")

        ax.set_title("GPT-2 Classification Metrics by Disease", fontsize=14, fontweight="bold")
        ax.set_xlabel("Disease Class")
        ax.set_ylabel("Score")
        ax.set_xticks(list(x))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_ylim(0, 1.1)
        ax.legend()

        return self._save(fig, filename)


def _format_symptom(symptom: str) -> str:
    """Convert snake_case symptom to Title Case for display."""
    return symptom.replace("_", " ").title()
