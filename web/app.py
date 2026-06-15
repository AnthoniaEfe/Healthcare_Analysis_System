"""
Local web dashboard for the Healthcare Symptom and Disease Analysis System.

Usage:
    python web/app.py
    python web/app.py --port 5050
    # Open http://127.0.0.1:5050
"""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

OUTPUT_DIR = config.OUTPUT_DIR

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)


def _read_csv_rows(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[:limit] if limit else rows


def _read_metrics() -> dict:
    path = config.EVALUATION_METRICS_CSV
    if not path.exists():
        return {"overall": {}, "per_class": []}

    overall = {}
    per_class = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) == 2 and row[0] in {
                "accuracy", "macro_precision", "macro_recall", "macro_f1"
            }:
                overall[row[0]] = float(row[1])
            elif len(row) == 5 and row[0] == "class":
                continue
            elif len(row) == 5:
                per_class.append({
                    "class": row[0],
                    "precision": float(row[1]),
                    "recall": float(row[2]),
                    "f1": float(row[3]),
                    "support": int(row[4]),
                })
    return {"overall": overall, "per_class": per_class}


def _pattern_stats() -> dict:
    frequent = _read_csv_rows(config.FREQUENT_PATTERNS_CSV)
    closed = _read_csv_rows(config.CLOSED_PATTERNS_CSV)
    maximal = _read_csv_rows(config.MAXIMAL_PATTERNS_CSV)
    return {
        "frequent_count": len(frequent),
        "closed_count": len(closed),
        "maximal_count": len(maximal),
        "top_frequent": frequent[:15],
        "top_maximal": maximal[:10],
    }


def _cluster_stats() -> dict:
    rows = _read_csv_rows(config.CLUSTERING_RESULTS_CSV)
    if not rows:
        return {"sizes": [], "total": 0}

    counts = Counter(r["cluster_label"] for r in rows)
    sizes = [
        {"label": label, "count": counts[label]}
        for label in sorted(counts.keys(), key=lambda x: -counts[x])
    ]
    return {"sizes": sizes, "total": len(rows)}


def _output_images() -> dict:
    charts = {
        "overview": ["disease_distribution.png", "symptom_frequencies.png"],
        "mining": ["frequent_patterns.png"],
        "classification": ["confusion_matrix.png", "prediction_results.png"],
        "clustering": ["cluster_assignments.png", "cluster_size_distribution.png"],
    }
    available = {}
    for section, files in charts.items():
        available[section] = [f for f in files if (OUTPUT_DIR / f).exists()]
    return available


def _pipeline_ready() -> bool:
    return config.PATIENTS_CSV.exists() and config.EVALUATION_METRICS_CSV.exists()


@app.route("/")
def index():
    metrics = _read_metrics()
    patterns = _pattern_stats()
    clusters = _cluster_stats()
    predictions = _read_csv_rows(config.DISEASE_PREDICTIONS_CSV, limit=8)
    images = _output_images()

    correct = sum(1 for p in _read_csv_rows(config.DISEASE_PREDICTIONS_CSV) if p.get("correct") == "True")
    total_preds = len(_read_csv_rows(config.DISEASE_PREDICTIONS_CSV))

    return render_template(
        "index.html",
        diseases=config.DISEASE_CLASSES,
        disease_count=len(config.DISEASE_CLASSES),
        symptom_count=len(config.SYMPTOM_VOCABULARY),
        patient_count=1200,
        pipeline_ready=_pipeline_ready(),
        metrics=metrics,
        patterns=patterns,
        clusters=clusters,
        predictions=predictions,
        prediction_accuracy=round(correct / total_preds, 4) if total_preds else None,
        images=images,
        cluster_labels=config.CLUSTER_LABELS,
        min_support=config.MIN_SUPPORT,
        kmeans_k=config.KMEANS_K,
        model_name=config.GPT2_MODEL_NAME,
    )


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or request.form.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please enter symptom text."}), 400

    if not config.MODEL_DIR.exists():
        return jsonify({
            "error": "Model not trained. Run: python main.py",
        }), 503

    from classification.predict import DiseasePredictor

    predictor = DiseasePredictor(config.MODEL_DIR)
    result = predictor.predict_disease(text)
    return jsonify(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Healthcare Analysis Dashboard")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 5050)),
        help="Port to run the server on (default: 5050)",
    )
    args = parser.parse_args()

    print("Healthcare Analysis Dashboard")
    print(f"Open http://127.0.0.1:{args.port} in your browser")
    app.run(debug=True, port=args.port)
