"""
Symptom extraction utilities.

Transforms patient records into transaction format for FP-Growth
and feature vectors for K-Means clustering.
"""

import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class SymptomExtractor:
    """
    Extracts structured symptom information from patient records.

    Supports two output modes:
        - Transaction lists for FP-Growth pattern mining
        - Numeric feature vectors for K-Means clustering
    """

    def __init__(
        self,
        symptom_vocabulary: List[str],
        clustering_features: List[str],
    ) -> None:
        """
        Args:
            symptom_vocabulary: Full list of known symptom tokens.
            clustering_features: Subset used as K-Means input features.
        """
        self.symptom_vocabulary = symptom_vocabulary
        self.clustering_features = clustering_features

    # ------------------------------------------------------------------
    # FP-Growth transactions
    # ------------------------------------------------------------------
    def record_to_transaction(self, record: Dict) -> List[str]:
        """
        Convert a patient record to a symptom transaction (itemset).

        Only symptoms with indicator value == 1 are included.
        Items are sorted alphabetically for FP-Tree consistency.

        Args:
            record: Single patient row dictionary.

        Returns:
            Sorted list of present symptom tokens.
        """
        transaction = [
            symptom
            for symptom in self.symptom_vocabulary
            if int(record.get(symptom, 0)) == 1
        ]
        return sorted(transaction)

    def records_to_transactions(self, records: List[Dict]) -> List[List[str]]:
        """
        Convert all patient records to FP-Growth transactions.

        Args:
            records: List of patient row dictionaries.

        Returns:
            List of sorted symptom itemsets.
        """
        transactions = [self.record_to_transaction(r) for r in records]
        logger.info(
            "Built %d transactions (avg length %.1f)",
            len(transactions),
            sum(len(t) for t in transactions) / max(len(transactions), 1),
        )
        return transactions

    def transactions_with_labels(
        self, records: List[Dict]
    ) -> List[Tuple[List[str], str]]:
        """
        Pair each transaction with its disease label for association analysis.

        Returns:
            List of (transaction, disease_label) tuples.
        """
        return [
            (self.record_to_transaction(r), r.get("Disease_Label", "Unknown"))
            for r in records
        ]

    # ------------------------------------------------------------------
    # K-Means feature vectors (pure Python lists)
    # ------------------------------------------------------------------
    def record_to_feature_vector(self, record: Dict) -> List[float]:
        """
        Build a numeric feature vector for K-Means clustering.

        Binary symptoms → 0.0 or 1.0
        Blood_Pressure, Sugar_Level → normalized to [0, 1] range

        Args:
            record: Single patient row dictionary.

        Returns:
            List of floats (one per clustering feature).
        """
        vector: List[float] = []

        for feature in self.clustering_features:
            if feature in ("blood_pressure", "sugar_level"):
                # Normalize continuous vitals to [0, 1]
                if feature == "blood_pressure":
                    raw = float(record.get("Blood_Pressure", 120.0))
                    normalized = (raw - 80.0) / 120.0  # range ~80–200
                else:
                    raw = float(record.get("Sugar_Level", 100.0))
                    normalized = (raw - 70.0) / 280.0  # range ~70–350
                vector.append(max(0.0, min(1.0, normalized)))
            else:
                vector.append(float(int(record.get(feature, 0))))

        return vector

    def records_to_feature_matrix(
        self, records: List[Dict]
    ) -> Tuple[List[List[float]], List[str]]:
        """
        Build feature matrix and patient ID list for clustering.

        Returns:
            (feature_matrix, patient_ids)
            feature_matrix[i] is the feature vector for patient_ids[i].
        """
        matrix = [self.record_to_feature_vector(r) for r in records]
        ids = [str(r.get("Patient_ID", i)) for i, r in enumerate(records)]
        logger.info(
            "Built feature matrix: %d patients × %d features",
            len(matrix), len(self.clustering_features),
        )
        return matrix, ids

    # ------------------------------------------------------------------
    # Symptom frequency analysis
    # ------------------------------------------------------------------
    def symptom_frequencies(
        self, records: List[Dict]
    ) -> Dict[str, int]:
        """
        Count how many patients exhibit each symptom.

        Returns:
            Dictionary mapping symptom → count, sorted by count descending.
        """
        counts: Dict[str, int] = {s: 0 for s in self.symptom_vocabulary}
        for record in records:
            for symptom in self.symptom_vocabulary:
                if int(record.get(symptom, 0)) == 1:
                    counts[symptom] += 1
        return dict(
            sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        )

    def disease_symptom_patterns(
        self, records: List[Dict], top_n: int = 5
    ) -> Dict[str, List[str]]:
        """
        For each disease, find the most common co-occurring symptoms.

        Returns:
            disease → list of top symptom tokens.
        """
        from collections import defaultdict

        disease_symptoms: Dict[str, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        for record in records:
            disease = record.get("Disease_Label", "Unknown")
            for symptom in self.symptom_vocabulary:
                if int(record.get(symptom, 0)) == 1:
                    disease_symptoms[disease][symptom] += 1

        result: Dict[str, List[str]] = {}
        for disease, sym_counts in disease_symptoms.items():
            top = sorted(sym_counts.items(), key=lambda x: (-x[1], x[0]))[:top_n]
            result[disease] = [s for s, _ in top]

        return result
