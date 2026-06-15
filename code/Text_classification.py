#!/usr/bin/env python3
"""
Part 2 – Text Classification with GPT-2 (Course Submission Entry Point)

Problem: Medical disease classification from free-text symptom descriptions.

Classes (10):
    Malaria, Typhoid, Pneumonia, COVID-19, Asthma, Migraine,
    Hypertension, Diabetes, Gastritis, Common Cold

Input:
    - Single line of text from stdin, OR
    - File path as first command-line argument

Output:
    Predicted disease label and confidence score.

Prerequisite:
    Train the model once from the project root:
        python main.py --skip-classification   # skip if only training needed
        python main.py                         # full pipeline (trains model)

Usage:
    echo "I have fever and chills" | python Text_classification.py
    python Text_classification.py
    python Text_classification.py --train    # fine-tune model then exit
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from classification.predict import DiseasePredictor
from classification.train_gpt2 import GPT2ClassifierTrainer
from preprocessing.data_cleaning import DataCleaner


def train_model() -> None:
    """Fine-tune DistilGPT-2 on the patient symptom dataset."""
    if not config.PATIENTS_CSV.exists():
        from data.generate_dataset import main as generate_main
        generate_main()

    cleaner = DataCleaner()
    records = cleaner.load_csv(config.PATIENTS_CSV)
    texts = cleaner.clean_all_texts()
    labels = cleaner.get_labels()

    train_texts, test_texts, train_labels, test_labels = cleaner.train_test_split(
        texts, labels,
        test_size=1 - config.TRAIN_TEST_SPLIT,
        random_seed=config.RANDOM_SEED,
    )

    trainer = GPT2ClassifierTrainer(
        model_name=config.GPT2_MODEL_NAME,
        num_labels=len(config.DISEASE_CLASSES),
        max_length=config.MAX_SEQUENCE_LENGTH,
        output_dir=config.MODEL_DIR,
        random_seed=config.RANDOM_SEED,
    )
    trainer.train(
        train_texts=train_texts,
        train_labels=train_labels,
        eval_texts=test_texts,
        eval_labels=test_labels,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        num_epochs=config.NUM_EPOCHS,
        warmup_steps=config.WARMUP_STEPS,
    )
    print(f"Model saved to {config.MODEL_DIR}", file=sys.stderr)


def classify_text(text: str) -> None:
    """Classify a symptom description and print the result."""
    text = text.strip()
    if not text:
        print("Error: empty input text.", file=sys.stderr)
        sys.exit(1)

    predictor = DiseasePredictor(config.MODEL_DIR)
    result = predictor.predict_disease(text)

    # Course output: predicted class label
    print(result["prediction"])
    print(f"Confidence: {result['confidence']:.4f}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GPT-2 disease classification from symptom text"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Fine-tune the model on patients.csv before exiting",
    )
    args = parser.parse_args()

    if args.train:
        train_model()
        return

    if not config.MODEL_DIR.exists():
        print(
            "Model not found. Run: python Text_classification.py --train",
            file=sys.stderr,
        )
        sys.exit(1)

    # Read text from stdin (single line or paragraph)
    if sys.stdin.isatty():
        print("Enter symptom description:", file=sys.stderr)
    text = sys.stdin.read()
    classify_text(text)


if __name__ == "__main__":
    main()
