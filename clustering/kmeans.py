"""
K-Means clustering implemented entirely in pure Python.

Uses only lists, tuples, dictionaries, and native math operations.
No numpy, pandas, sklearn, or scipy dependencies.

Implements:
    - Euclidean distance computation
    - Cluster assignment with smallest-index tie-breaking
    - Centroid update (mean of assigned points)
    - Convergence detection (centroid movement < tolerance)
"""

import csv
import logging
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class KMeansClusterer:
    """
    Pure-Python K-Means clustering algorithm.

    Attributes:
        k:              Number of clusters.
        max_iterations: Maximum number of iteration cycles.
        tolerance:      Convergence threshold for centroid movement.
        random_seed:    Seed for reproducible centroid initialization.
    """

    def __init__(
        self,
        k: int = 5,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        random_seed: int = 42,
    ) -> None:
        self.k = k
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_seed = random_seed

        self.centroids: List[List[float]] = []
        self.assignments: List[int] = []
        self.iterations_run: int = 0
        self.converged: bool = False

    # ------------------------------------------------------------------
    # Distance computation
    # ------------------------------------------------------------------
    @staticmethod
    def euclidean_distance(point_a: List[float], point_b: List[float]) -> float:
        """
        Compute Euclidean distance between two feature vectors.

        d(a, b) = sqrt( Σ (a_i - b_i)² )

        Args:
            point_a: First feature vector.
            point_b: Second feature vector (same dimensionality).

        Returns:
            Non-negative distance value.
        """
        if len(point_a) != len(point_b):
            raise ValueError(
                f"Dimension mismatch: {len(point_a)} vs {len(point_b)}"
            )
        squared_sum = sum((a - b) ** 2 for a, b in zip(point_a, point_b))
        return math.sqrt(squared_sum)

    # ------------------------------------------------------------------
    # Centroid initialization
    # ------------------------------------------------------------------
    def _initialize_centroids(
        self, data: List[List[float]]
    ) -> List[List[float]]:
        """
        Randomly select k data points as initial centroids.

        Uses random_seed for reproducibility.
        """
        random.seed(self.random_seed)
        indices = random.sample(range(len(data)), min(self.k, len(data)))
        return [list(data[i]) for i in indices]

    # ------------------------------------------------------------------
    # Assignment step
    # ------------------------------------------------------------------
    def _assign_clusters(
        self,
        data: List[List[float]],
        centroids: List[List[float]],
    ) -> List[int]:
        """
        Assign each data point to the nearest centroid.

        Tie-breaking rule:
            If a point is equidistant from multiple centroids,
            assign it to the cluster with the smallest index.

        Args:
            data:      Feature matrix (list of vectors).
            centroids: Current centroid positions.

        Returns:
            List of cluster index assignments (one per data point).
        """
        assignments: List[int] = []

        for point in data:
            distances = [
                self.euclidean_distance(point, centroid)
                for centroid in centroids
            ]
            min_distance = min(distances)

            # Tie-break: choose smallest cluster index among equidistant centroids
            best_cluster = min(
                i for i, d in enumerate(distances) if d == min_distance
            )
            assignments.append(best_cluster)

        return assignments

    # ------------------------------------------------------------------
    # Update step
    # ------------------------------------------------------------------
    @staticmethod
    def _update_centroids(
        data: List[List[float]],
        assignments: List[int],
        k: int,
        num_features: int,
        old_centroids: List[List[float]],
    ) -> List[List[float]]:
        """
        Recompute centroids as the mean of assigned data points.

        Empty clusters retain their previous centroid to avoid collapse.

        Args:
            data:          Feature matrix.
            assignments:   Current cluster assignments.
            k:             Number of clusters.
            num_features:  Dimensionality of feature vectors.
            old_centroids: Previous centroid positions (fallback for empty clusters).

        Returns:
            Updated centroid list.
        """
        new_centroids: List[List[float]] = []

        for cluster_id in range(k):
            cluster_points = [
                data[i]
                for i, a in enumerate(assignments)
                if a == cluster_id
            ]

            if cluster_points:
                # Mean along each feature dimension
                centroid = [
                    sum(p[f] for p in cluster_points) / len(cluster_points)
                    for f in range(num_features)
                ]
                new_centroids.append(centroid)
            else:
                # Empty cluster: keep old centroid
                new_centroids.append(list(old_centroids[cluster_id]))

        return new_centroids

    # ------------------------------------------------------------------
    # Convergence check
    # ------------------------------------------------------------------
    def _check_convergence(
        self,
        old_centroids: List[List[float]],
        new_centroids: List[List[float]],
    ) -> bool:
        """
        Determine whether centroids have stabilized.

        Converged when maximum centroid movement < tolerance.

        Returns:
            True if algorithm has converged.
        """
        max_shift = 0.0
        for old, new in zip(old_centroids, new_centroids):
            shift = self.euclidean_distance(old, new)
            if shift > max_shift:
                max_shift = shift

        return max_shift < self.tolerance

    # ------------------------------------------------------------------
    # Main fit method
    # ------------------------------------------------------------------
    def fit(self, data: List[List[float]]) -> "KMeansClusterer":
        """
        Run K-Means clustering on the feature matrix.

        Args:
            data: List of feature vectors (each vector is a list of floats).

        Returns:
            self (for method chaining).
        """
        if not data:
            raise ValueError("Cannot cluster empty dataset.")
        if self.k > len(data):
            raise ValueError(
                f"k={self.k} exceeds number of data points ({len(data)})."
            )

        num_features = len(data[0])
        self.centroids = self._initialize_centroids(data)
        self.converged = False

        for iteration in range(self.max_iterations):
            # --- Assignment step ---
            self.assignments = self._assign_clusters(data, self.centroids)

            # --- Update step ---
            new_centroids = self._update_centroids(
                data,
                self.assignments,
                self.k,
                num_features,
                self.centroids,
            )

            # --- Convergence check ---
            if self._check_convergence(self.centroids, new_centroids):
                self.centroids = new_centroids
                self.converged = True
                self.iterations_run = iteration + 1
                logger.info(
                    "K-Means converged after %d iterations", self.iterations_run
                )
                break

            self.centroids = new_centroids
            self.iterations_run = iteration + 1
        else:
            logger.info(
                "K-Means reached max_iterations=%d without full convergence",
                self.max_iterations,
            )

        return self

    # ------------------------------------------------------------------
    # Cluster statistics
    # ------------------------------------------------------------------
    def cluster_sizes(self) -> Dict[int, int]:
        """Return the number of data points in each cluster."""
        sizes: Dict[int, int] = {i: 0 for i in range(self.k)}
        for assignment in self.assignments:
            sizes[assignment] += 1
        return sizes

    def get_cluster_groups(
        self, patient_ids: List[str]
    ) -> Dict[int, List[str]]:
        """
        Group patient IDs by cluster assignment.

        Returns:
            cluster_id → list of patient IDs.
        """
        groups: Dict[int, List[str]] = {i: [] for i in range(self.k)}
        for pid, cluster in zip(patient_ids, self.assignments):
            groups[cluster].append(pid)
        return groups

    def interpret_clusters(
        self,
        feature_names: List[str],
        cluster_labels: Optional[Dict[int, str]] = None,
    ) -> Dict[int, Dict]:
        """
        Produce human-readable cluster summaries based on centroid values.

        Returns:
            cluster_id → {label, size, dominant_features, centroid}
        """
        sizes = self.cluster_sizes()
        interpretations: Dict[int, Dict] = {}

        for cluster_id in range(self.k):
            centroid = self.centroids[cluster_id]

            # Identify dominant features (centroid value > 0.5)
            dominant = [
                feature_names[i]
                for i, val in enumerate(centroid)
                if val > 0.5
            ]

            label = (
                cluster_labels.get(cluster_id, f"Cluster {cluster_id}")
                if cluster_labels
                else f"Cluster {cluster_id}"
            )

            interpretations[cluster_id] = {
                "label": label,
                "size": sizes[cluster_id],
                "dominant_features": dominant,
                "centroid": [round(v, 4) for v in centroid],
            }

        return interpretations

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    def save_results(
        self,
        patient_ids: List[str],
        output_path: Path,
        cluster_labels: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Save clustering results to CSV.

        Columns: patient_id, cluster_id, cluster_label
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["patient_id", "cluster_id", "cluster_label"])
            for pid, cluster in zip(patient_ids, self.assignments):
                label = (
                    cluster_labels.get(cluster, f"Cluster {cluster}")
                    if cluster_labels
                    else f"Cluster {cluster}"
                )
                writer.writerow([pid, cluster, label])

        logger.info("Saved clustering results to %s", output_path)
