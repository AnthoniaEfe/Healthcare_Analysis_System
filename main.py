"""
Main entry point for the Healthcare Symptom and Disease Analysis System.

Orchestrates all three analysis pipelines:
    1. FP-Growth pattern mining (frequent, closed, maximal)
    2. GPT-2 disease classification
    3. K-Means patient clustering

Usage:
    python main.py                  # Run full pipeline
    python main.py --skip-training  # Skip GPT-2 training (use saved model)
    python main.py --generate-data  # Regenerate synthetic dataset only
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from classification.evaluate import ClassificationEvaluator
from classification.predict import DiseasePredictor
from classification.train_gpt2 import GPT2ClassifierTrainer
from clustering.kmeans import KMeansClusterer
from pattern_mining.closed_patterns import ClosedPatternMiner
from pattern_mining.fp_growth import FPGrowthMiner
from pattern_mining.maximal_patterns import MaximalPatternMiner
from preprocessing.data_cleaning import DataCleaner
from preprocessing.symptom_extraction import SymptomExtractor
from reports.generate_report import ReportGenerator
from visualization.charts import HealthcareVisualizer


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with timestamped format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=config.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(config.OUTPUT_DIR / "pipeline.log", mode="w"),
        ],
    )


def ensure_directories() -> None:
    """Create output and report directories if they do not exist."""
    for directory in [config.OUTPUT_DIR, config.REPORT_DIR, config.MODEL_DIR, config.DATA_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def generate_data_if_missing() -> None:
    """Generate synthetic patient dataset if CSV does not exist."""
    if not config.PATIENTS_CSV.exists():
        logging.info("Dataset not found. Generating synthetic data...")
        from data.generate_dataset import main as generate_main
        generate_main()
    else:
        logging.info("Using existing dataset: %s", config.PATIENTS_CSV)


# ---------------------------------------------------------------------------
# Pipeline 1: Pattern Mining
# ---------------------------------------------------------------------------
def run_pattern_mining(
    records: list,
    extractor: SymptomExtractor,
) -> dict:
    """Execute FP-Growth, closed, and maximal pattern mining."""
    logger = logging.getLogger("pattern_mining")
    logger.info("=" * 60)
    logger.info("PIPELINE 1: FP-Growth Pattern Mining")
    logger.info("=" * 60)

    transactions = extractor.records_to_transactions(records)
    num_transactions = len(transactions)
    min_support_count = max(
        config.MIN_SUPPORT_COUNT,
        int(num_transactions * config.MIN_SUPPORT),
    )

    # --- Frequent patterns ---
    miner = FPGrowthMiner(min_support=min_support_count)
    frequent_patterns = miner.mine(transactions)
    FPGrowthMiner.save_patterns(frequent_patterns, config.FREQUENT_PATTERNS_CSV)

    logger.info("Top 10 frequent patterns:")
    for line in FPGrowthMiner.format_pattern_output(frequent_patterns)[:10]:
        logger.info("  %s", line)

    # --- Closed patterns ---
    closed_miner = ClosedPatternMiner(frequent_patterns)
    closed_patterns = closed_miner.mine()
    ClosedPatternMiner.save_patterns(closed_patterns, config.CLOSED_PATTERNS_CSV)

    # --- Maximal patterns ---
    maximal_miner = MaximalPatternMiner(frequent_patterns)
    maximal_patterns = maximal_miner.mine()
    MaximalPatternMiner.save_patterns(maximal_patterns, config.MAXIMAL_PATTERNS_CSV)

    # Disease-associated pattern analysis
    labeled_transactions = extractor.transactions_with_labels(records)
    disease_pattern_counts: dict = {}
    for transaction, disease in labeled_transactions:
        if transaction:
            key = (disease, " ".join(sorted(transaction)))
            disease_pattern_counts[key] = disease_pattern_counts.get(key, 0) + 1

    top_disease_patterns = sorted(
        disease_pattern_counts.items(), key=lambda x: -x[1]
    )[:10]
    logger.info("Top disease-associated symptom patterns:")
    for (disease, pattern), count in top_disease_patterns:
        logger.info("  [%s] %s → %d patients", disease, pattern, count)

    sorted_frequent = FPGrowthMiner.sort_patterns(frequent_patterns)

    return {
        "num_frequent": len(frequent_patterns),
        "num_closed": len(closed_patterns),
        "num_maximal": len(maximal_patterns),
        "min_support": min_support_count,
        "top_patterns": sorted_frequent[:20],
        "frequent_patterns": frequent_patterns,
    }


# ---------------------------------------------------------------------------
# Pipeline 2: GPT-2 Classification
# ---------------------------------------------------------------------------
def run_classification(
    records: list,
    cleaner: DataCleaner,
    skip_training: bool = False,
) -> dict:
    """Fine-tune (or load) GPT-2 and evaluate on test set."""
    logger = logging.getLogger("classification")
    logger.info("=" * 60)
    logger.info("PIPELINE 2: GPT-2 Disease Classification")
    logger.info("=" * 60)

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

    if not skip_training or not config.MODEL_DIR.exists():
        logger.info("Training GPT-2 classifier...")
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
    else:
        logger.info("Skipping training; loading saved model...")
        trainer.load_saved_model()

    # --- Inference on test set ---
    predictor = DiseasePredictor(config.MODEL_DIR)
    predictor.load()

    y_pred = []
    confidences = []
    for text in test_texts:
        result = predictor.predict_disease(text)
        y_pred.append(result["prediction"])
        confidences.append(result["confidence"])

    # --- Evaluation ---
    evaluator = ClassificationEvaluator(config.DISEASE_CLASSES)
    eval_results = evaluator.evaluate(test_labels, y_pred)
    evaluator.save_metrics(eval_results, config.EVALUATION_METRICS_CSV)
    evaluator.save_predictions(
        test_texts, test_labels, y_pred, confidences,
        config.DISEASE_PREDICTIONS_CSV,
    )

    logger.info("Classification Results:")
    logger.info("  Accuracy:    %.4f", eval_results["accuracy"])
    logger.info("  Macro F1:    %.4f", eval_results["macro_f1"])
    logger.info("  Macro Prec:  %.4f", eval_results["macro_precision"])
    logger.info("  Macro Recall: %.4f", eval_results["macro_recall"])

    return eval_results


# ---------------------------------------------------------------------------
# Pipeline 3: K-Means Clustering
# ---------------------------------------------------------------------------
def run_clustering(
    records: list,
    extractor: SymptomExtractor,
) -> dict:
    """Run pure-Python K-Means clustering on patient feature vectors."""
    logger = logging.getLogger("clustering")
    logger.info("=" * 60)
    logger.info("PIPELINE 3: K-Means Cluster Analysis")
    logger.info("=" * 60)

    feature_matrix, patient_ids = extractor.records_to_feature_matrix(records)

    clusterer = KMeansClusterer(
        k=config.KMEANS_K,
        max_iterations=config.KMEANS_MAX_ITERATIONS,
        tolerance=config.KMEANS_TOLERANCE,
        random_seed=config.RANDOM_SEED,
    )
    clusterer.fit(feature_matrix)

    interpretations = clusterer.interpret_clusters(
        config.CLUSTERING_FEATURES,
        config.CLUSTER_LABELS,
    )

    clusterer.save_results(
        patient_ids,
        config.CLUSTERING_RESULTS_CSV,
        config.CLUSTER_LABELS,
    )

    logger.info("K-Means converged: %s (iterations: %d)", clusterer.converged, clusterer.iterations_run)
    for cluster_id, info in interpretations.items():
        logger.info(
            "  Cluster %d — %s: %d patients, dominant: %s",
            cluster_id, info["label"], info["size"],
            ", ".join(info["dominant_features"]) or "none",
        )

    return {
        "num_clusters": config.KMEANS_K,
        "converged": clusterer.converged,
        "iterations": clusterer.iterations_run,
        "interpretations": interpretations,
        "assignments": clusterer.assignments,
        "cluster_sizes": clusterer.cluster_sizes(),
    }


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def run_visualizations(
    records: list,
    pattern_stats: dict,
    classification_results: dict,
    clustering_results: dict,
    extractor: SymptomExtractor,
) -> None:
    """Generate all required charts."""
    logger = logging.getLogger("visualization")
    logger.info("=" * 60)
    logger.info("Generating Visualizations")
    logger.info("=" * 60)

    viz = HealthcareVisualizer(config.OUTPUT_DIR)

    disease_counts = Counter(r["Disease_Label"] for r in records)
    viz.plot_disease_distribution(dict(disease_counts))

    symptom_freqs = extractor.symptom_frequencies(records)
    viz.plot_symptom_frequencies(symptom_freqs)

    top_patterns = pattern_stats.get("top_patterns", [])
    if top_patterns:
        viz.plot_frequent_patterns(top_patterns)

    viz.plot_cluster_assignments(
        clustering_results["assignments"],
        config.CLUSTER_LABELS,
    )
    viz.plot_cluster_sizes(
        clustering_results["cluster_sizes"],
        config.CLUSTER_LABELS,
    )

    if "confusion_matrix" in classification_results:
        viz.plot_confusion_matrix(
            classification_results["confusion_matrix"],
            classification_results["labels"],
        )
    if "per_class" in classification_results:
        viz.plot_prediction_results(classification_results["per_class"])

    logger.info("All visualizations saved to %s", config.OUTPUT_DIR)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def run_report(
    records: list,
    pattern_stats: dict,
    classification_results: dict,
    clustering_results: dict,
) -> None:
    """Generate the academic Word report."""
    logger = logging.getLogger("report")
    logger.info("=" * 60)
    logger.info("Generating Academic Report")
    logger.info("=" * 60)

    dataset_stats = {
        "total_patients": len(records),
        "num_diseases": len(config.DISEASE_CLASSES),
        "num_symptoms": len(config.SYMPTOM_VOCABULARY),
        "diseases": config.DISEASE_CLASSES,
    }

    generator = ReportGenerator(config.FINAL_REPORT_DOCX)
    generator.generate(
        dataset_stats=dataset_stats,
        pattern_stats=pattern_stats,
        classification_results=classification_results,
        clustering_results=clustering_results,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Healthcare Symptom and Disease Analysis System"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip GPT-2 training and use saved model",
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Regenerate synthetic dataset and exit",
    )
    parser.add_argument(
        "--skip-classification",
        action="store_true",
        help="Skip GPT-2 classification pipeline",
    )
    args = parser.parse_args()

    ensure_directories()
    setup_logging(config.LOG_LEVEL)

    if args.generate_data:
        from data.generate_dataset import main as generate_main
        generate_main()
        return

    generate_data_if_missing()

    # Load data
    cleaner = DataCleaner()
    records = cleaner.load_csv(config.PATIENTS_CSV)

    extractor = SymptomExtractor(
        symptom_vocabulary=config.SYMPTOM_VOCABULARY,
        clustering_features=config.CLUSTERING_FEATURES,
    )

    # Run pipelines
    pattern_stats = run_pattern_mining(records, extractor)

    classification_results = {}
    if not args.skip_classification:
        classification_results = run_classification(
            records, cleaner, skip_training=args.skip_training
        )

    clustering_results = run_clustering(records, extractor)

    run_visualizations(
        records, pattern_stats, classification_results, clustering_results, extractor
    )

    run_report(records, pattern_stats, classification_results, clustering_results)

    logging.info("=" * 60)
    logging.info("Pipeline complete. Outputs in: %s", config.OUTPUT_DIR)
    logging.info("Report saved to: %s", config.FINAL_REPORT_DOCX)
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
