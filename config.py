"""
Configuration module for the Healthcare Symptom and Disease Analysis System.

Centralizes all paths, hyperparameters, and reproducibility settings
so experiments remain consistent across pattern mining, classification,
and clustering pipelines.
"""

from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).parent.resolve()
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
REPORT_DIR: Path = PROJECT_ROOT / "reports"
MODEL_DIR: Path = OUTPUT_DIR / "models" / "gpt2_classifier"

PATIENTS_CSV: Path = DATA_DIR / "patients.csv"
FREQUENT_PATTERNS_CSV: Path = OUTPUT_DIR / "frequent_patterns.csv"
CLOSED_PATTERNS_CSV: Path = OUTPUT_DIR / "closed_patterns.csv"
MAXIMAL_PATTERNS_CSV: Path = OUTPUT_DIR / "maximal_patterns.csv"
DISEASE_PREDICTIONS_CSV: Path = OUTPUT_DIR / "disease_predictions.csv"
CLUSTERING_RESULTS_CSV: Path = OUTPUT_DIR / "clustering_results.csv"
EVALUATION_METRICS_CSV: Path = OUTPUT_DIR / "evaluation_metrics.csv"
FINAL_REPORT_DOCX: Path = REPORT_DIR / "final_report.docx"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Disease classes (10 categories)
# ---------------------------------------------------------------------------
DISEASE_CLASSES: List[str] = [
    "Malaria",
    "Typhoid",
    "Pneumonia",
    "COVID-19",
    "Asthma",
    "Migraine",
    "Hypertension",
    "Diabetes",
    "Gastritis",
    "Common Cold",
]

# ---------------------------------------------------------------------------
# Symptom vocabulary (30+ features for clustering / mining)
# ---------------------------------------------------------------------------
SYMPTOM_VOCABULARY: List[str] = [
    "fever",
    "headache",
    "fatigue",
    "cough",
    "nausea",
    "chest_pain",
    "difficulty_breathing",
    "blood_pressure",
    "sugar_level",
    "chills",
    "sweating",
    "body_pain",
    "sore_throat",
    "runny_nose",
    "sneezing",
    "vomiting",
    "diarrhea",
    "abdominal_pain",
    "loss_of_appetite",
    "weight_loss",
    "dizziness",
    "muscle_ache",
    "joint_pain",
    "rash",
    "shortness_of_breath",
    "wheezing",
    "blurred_vision",
    "frequent_urination",
    "thirst",
    "heartburn",
    "bloating",
    "constipation",
    "confusion",
    "loss_of_taste",
    "loss_of_smell",
]

# Disease → typical symptom profiles (used by synthetic data generator)
DISEASE_SYMPTOM_PROFILES: dict = {
    "Malaria": [
        "fever", "headache", "chills", "sweating", "body_pain",
        "fatigue", "nausea", "vomiting", "muscle_ache",
    ],
    "Typhoid": [
        "fever", "headache", "fatigue", "abdominal_pain", "loss_of_appetite",
        "constipation", "diarrhea", "rash", "confusion",
    ],
    "Pneumonia": [
        "fever", "cough", "chest_pain", "difficulty_breathing",
        "fatigue", "sweating", "nausea", "muscle_ache", "confusion",
    ],
    "COVID-19": [
        "fever", "cough", "fatigue", "loss_of_taste", "loss_of_smell",
        "difficulty_breathing", "headache", "body_pain", "sore_throat",
    ],
    "Asthma": [
        "wheezing", "shortness_of_breath", "cough", "chest_pain",
        "difficulty_breathing", "fatigue",
    ],
    "Migraine": [
        "headache", "nausea", "vomiting", "dizziness", "blurred_vision",
        "fatigue",
    ],
    "Hypertension": [
        "headache", "dizziness", "blurred_vision", "chest_pain",
        "blood_pressure", "fatigue",
    ],
    "Diabetes": [
        "frequent_urination", "thirst", "fatigue", "blurred_vision",
        "weight_loss", "sugar_level",
    ],
    "Gastritis": [
        "abdominal_pain", "nausea", "vomiting", "heartburn", "bloating",
        "loss_of_appetite", "fatigue",
    ],
    "Common Cold": [
        "runny_nose", "sneezing", "sore_throat", "cough", "headache",
        "fatigue", "fever",
    ],
}

# ---------------------------------------------------------------------------
# Pattern mining (FP-Growth)
# ---------------------------------------------------------------------------
MIN_SUPPORT: float = 0.05  # Minimum support as fraction of transactions
MIN_SUPPORT_COUNT: int = 50  # Absolute minimum support count

# ---------------------------------------------------------------------------
# GPT-2 classification
# ---------------------------------------------------------------------------
GPT2_MODEL_NAME: str = "distilgpt2"  # Smaller variant for faster training
MAX_SEQUENCE_LENGTH: int = 128
TRAIN_TEST_SPLIT: float = 0.8
BATCH_SIZE: int = 8
LEARNING_RATE: float = 5e-5
NUM_EPOCHS: int = 3
WARMUP_STEPS: int = 100

# ---------------------------------------------------------------------------
# K-Means clustering (pure Python)
# ---------------------------------------------------------------------------
KMEANS_K: int = 5
KMEANS_MAX_ITERATIONS: int = 100
KMEANS_TOLERANCE: float = 1e-4

# Clustering feature columns (binary symptom presence + numeric vitals)
CLUSTERING_FEATURES: List[str] = [
    "fever",
    "headache",
    "fatigue",
    "cough",
    "nausea",
    "chest_pain",
    "difficulty_breathing",
    "blood_pressure",
    "sugar_level",
]

# Human-readable cluster labels (assigned post-hoc by dominant symptoms)
CLUSTER_LABELS: dict = {
    0: "Respiratory Disease Group",
    1: "Fever-Based Disease Group",
    2: "Chronic Disease Group",
    3: "Gastrointestinal Group",
    4: "General Symptom Group",
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
