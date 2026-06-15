#!/usr/bin/env python3
"""
Part 3 – Cluster Analysis (Course Submission Entry Point)

Pure-Python K-Means clustering with course-specified I/O format.
No numpy, pandas, sklearn, or scipy.

Input format:
    Line 1: N k          (number of points, number of clusters)
    Next N lines:        point coordinates (space-separated floats)
    Next k lines:        initial cluster centroids

Output format:
    One line: cluster-id for each point (0-indexed), space-separated

Tie-breaking: assign to the smallest-indexed cluster when distances tie.

Usage:
    python cluster_analysis.py < input.txt
"""

import math
import sys
from typing import List


def euclidean_distance(point_a: List[float], point_b: List[float]) -> float:
    """Compute Euclidean distance between two points."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(point_a, point_b)))


def assign_clusters(
    data: List[List[float]],
    centroids: List[List[float]],
) -> List[int]:
    """
    Assign each point to the nearest centroid.
    Ties → smallest cluster index.
    """
    assignments: List[int] = []
    for point in data:
        distances = [euclidean_distance(point, c) for c in centroids]
        min_dist = min(distances)
        best = min(i for i, d in enumerate(distances) if d == min_dist)
        assignments.append(best)
    return assignments


def update_centroids(
    data: List[List[float]],
    assignments: List[int],
    k: int,
    num_features: int,
    old_centroids: List[List[float]],
) -> List[List[float]]:
    """Recompute centroids as cluster means; empty clusters keep old centroid."""
    new_centroids: List[List[float]] = []
    for cluster_id in range(k):
        cluster_points = [
            data[i] for i, a in enumerate(assignments) if a == cluster_id
        ]
        if cluster_points:
            centroid = [
                sum(p[f] for p in cluster_points) / len(cluster_points)
                for f in range(num_features)
            ]
            new_centroids.append(centroid)
        else:
            new_centroids.append(list(old_centroids[cluster_id]))
    return new_centroids


def centroids_equal(
    a: List[List[float]],
    b: List[List[float]],
    tolerance: float = 1e-9,
) -> bool:
    """Return True if all centroid coordinates are within tolerance."""
    for ca, cb in zip(a, b):
        if euclidean_distance(ca, cb) > tolerance:
            return False
    return True


def kmeans(
    data: List[List[float]],
    initial_centroids: List[List[float]],
    max_iterations: int = 1000,
) -> List[int]:
    """
    Run K-Means until centroid positions stabilise.

    Args:
        data:               N feature vectors.
        initial_centroids:  k starting centroid positions (from input).
        max_iterations:     Safety limit on iteration count.

    Returns:
        Final cluster assignment for each data point.
    """
    k = len(initial_centroids)
    num_features = len(data[0])
    centroids = [list(c) for c in initial_centroids]
    assignments: List[int] = []

    for _ in range(max_iterations):
        assignments = assign_clusters(data, centroids)
        new_centroids = update_centroids(
            data, assignments, k, num_features, centroids
        )
        if centroids_equal(centroids, new_centroids):
            break
        centroids = new_centroids

    return assignments


def read_input(lines: list) -> tuple:
    """Parse course-format clustering input."""
    if not lines:
        raise ValueError("Empty input.")

    parts = lines[0].split()
    n = int(parts[0])
    k = int(parts[1])

    data: List[List[float]] = []
    idx = 1
    for _ in range(n):
        data.append([float(x) for x in lines[idx].split()])
        idx += 1

    centroids: List[List[float]] = []
    for _ in range(k):
        centroids.append([float(x) for x in lines[idx].split()])
        idx += 1

    return data, centroids


def main() -> None:
    raw = sys.stdin.read().splitlines()
    data, centroids = read_input(raw)
    assignments = kmeans(data, centroids)
    print(" ".join(str(a) for a in assignments))


if __name__ == "__main__":
    main()
