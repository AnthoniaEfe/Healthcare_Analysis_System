"""
Data cleaning and loading utilities.

Provides CSV loading, text normalization, and train/test splitting
for the classification pipeline.
"""

import csv
import logging
import re
import string
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Handles loading patient CSV data and cleaning free-text symptom
    descriptions for downstream ML tasks.
    """

    def __init__(self) -> None:
        self._records: List[Dict] = []

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_csv(self, filepath: Path) -> List[Dict]:
        """
        Load patient records from a CSV file.

        Args:
            filepath: Path to patients.csv.

        Returns:
            List of row dictionaries keyed by column name.

        Raises:
            FileNotFoundError: If the CSV does not exist.
            ValueError: If the file is empty or malformed.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset not found: {filepath}")

        with open(filepath, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV has no header row: {filepath}")
            self._records = [dict(row) for row in reader]

        if not self._records:
            raise ValueError(f"CSV contains no data rows: {filepath}")

        logger.info("Loaded %d records from %s", len(self._records), filepath)
        return self._records

    @property
    def records(self) -> List[Dict]:
        """Return the currently loaded records."""
        return self._records

    # ------------------------------------------------------------------
    # Text cleaning
    # ------------------------------------------------------------------
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Normalize symptom description text.

        Steps:
            1. Lowercase
            2. Remove punctuation
            3. Collapse whitespace
            4. Strip leading/trailing spaces

        Args:
            text: Raw symptom description.

        Returns:
            Cleaned text string.
        """
        if not text:
            return ""

        text = text.lower()
        # Remove punctuation but keep alphanumeric and spaces
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Remove any remaining special characters (keep letters, digits, spaces)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def clean_all_texts(self, text_column: str = "Symptoms_Text") -> List[str]:
        """
        Clean the symptom text column for every loaded record.

        Args:
            text_column: Name of the free-text column.

        Returns:
            List of cleaned text strings.
        """
        return [self.clean_text(r.get(text_column, "")) for r in self._records]

    # ------------------------------------------------------------------
    # Train / test split
    # ------------------------------------------------------------------
    @staticmethod
    def train_test_split(
        texts: List[str],
        labels: List[str],
        test_size: float = 0.2,
        random_seed: int = 42,
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Stratified-like random split of texts and labels.

        Args:
            texts: Input symptom descriptions.
            labels: Corresponding disease labels.
            test_size: Fraction reserved for testing (0–1).
            random_seed: Seed for reproducibility.

        Returns:
            (train_texts, test_texts, train_labels, test_labels)
        """
        import random

        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")

        indices = list(range(len(texts)))
        random.seed(random_seed)
        random.shuffle(indices)

        split_point = int(len(indices) * (1 - test_size))
        train_idx = indices[:split_point]
        test_idx = indices[split_point:]

        train_texts = [texts[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        train_labels = [labels[i] for i in train_idx]
        test_labels = [labels[i] for i in test_idx]

        logger.info(
            "Split %d records → train=%d, test=%d",
            len(texts), len(train_texts), len(test_texts),
        )
        return train_texts, test_texts, train_labels, test_labels

    # ------------------------------------------------------------------
    # Type coercion helpers
    # ------------------------------------------------------------------
    @staticmethod
    def coerce_numeric(value: str, default: float = 0.0) -> float:
        """Safely convert a CSV string to float."""
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    def get_labels(self, label_column: str = "Disease_Label") -> List[str]:
        """Extract disease labels from loaded records."""
        return [r.get(label_column, "") for r in self._records]

    def get_patient_ids(self) -> List[str]:
        """Extract patient IDs from loaded records."""
        return [r.get("Patient_ID", "") for r in self._records]
