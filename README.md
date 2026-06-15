# Healthcare Symptom and Disease Analysis System

A university Data Science and Applications course project that integrates **FP-Growth pattern mining**, **GPT-2 text classification**, and **pure-Python K-Means clustering** to analyze patient symptoms, discover disease relationships, and group patients with similar health profiles.

---

## Features

| Component | Technique | Implementation |
|-----------|-----------|----------------|
| Pattern Mining | FP-Growth | Built from scratch (no mlxtend/pyfpgrowth) |
| Closed Patterns | Post-processing on frequent itemsets | Custom implementation |
| Maximal Patterns | Superset filtering | Custom implementation |
| Text Classification | DistilGPT-2 fine-tuning | Hugging Face Transformers |
| Cluster Analysis | K-Means | Pure Python only (no numpy/sklearn) |

---

## Project Structure

```
healthcare_analysis_system/
├── data/
│   ├── generate_dataset.py    # Synthetic data generator (1200 patients)
│   └── patients.csv           # Generated dataset
├── pattern_mining/
│   ├── fp_growth.py           # FP-Tree + FP-Growth from scratch
│   ├── closed_patterns.py     # Closed frequent pattern mining
│   └── maximal_patterns.py    # Maximal frequent pattern mining
├── classification/
│   ├── train_gpt2.py          # Fine-tuning pipeline
│   ├── predict.py             # predict_disease() inference
│   └── evaluate.py            # Metrics + confusion matrix
├── clustering/
│   └── kmeans.py              # Pure-Python K-Means
├── preprocessing/
│   ├── data_cleaning.py       # CSV loading + text normalization
│   └── symptom_extraction.py  # Transaction + feature vector builders
├── visualization/
│   └── charts.py              # matplotlib/seaborn charts
├── reports/
│   └── generate_report.py     # Academic Word report generator
├── code/                      # Course submission entry points
│   ├── pattern_mining.py      # Part 1 – stdin/stdout I/O
│   ├── Text_classification.py  # Part 2 – GPT-2 classification
│   ├── cluster_analysis.py    # Part 3 – K-Means I/O
│   └── sample_inputs/         # Official course test cases
├── web/                       # Local dashboard (Flask)
│   ├── app.py
│   ├── static/style.css
│   └── templates/index.html
├── outputs/                   # All generated artifacts
├── config.py                  # Central configuration
├── main.py                    # Pipeline orchestrator
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

Create and activate a virtual environment (required on macOS with Homebrew Python):

```bash
cd healthcare_analysis_system
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use `python -m pip` (not bare `pip`) so installs go into the venv even if shell aliases point elsewhere.

### 2. Generate Dataset (optional — auto-generated on first run)

```bash
python data/generate_dataset.py
```

This creates `data/patients.csv` with **1,200 patient records**, **10 disease classes**, and **35 symptom features**.

### 3. Run Full Pipeline

```bash
python main.py
```

Options:

```bash
python main.py --skip-training       # Use saved GPT-2 model
python main.py --skip-classification # Skip GPT-2 entirely
python main.py --generate-data       # Regenerate dataset only
```

### 4. Launch Web Dashboard

View all pipeline outputs in a local browser UI:

```bash
python web/app.py
# Open http://127.0.0.1:5050

# Use a different port if needed:
python web/app.py --port 8080
```

The dashboard includes an overview, pattern mining results, classification metrics with live prediction, and clustering analysis with chart explanations.

---

## Output Files

After running the pipeline, find all artifacts in `outputs/`:

| File | Description |
|------|-------------|
| `frequent_patterns.csv` | FP-Growth frequent itemsets with support counts |
| `closed_patterns.csv` | Closed frequent patterns |
| `maximal_patterns.csv` | Maximal frequent patterns |
| `disease_predictions.csv` | GPT-2 test set predictions |
| `clustering_results.csv` | Patient cluster assignments |
| `evaluation_metrics.csv` | Accuracy, precision, recall, F1 |
| `*.png` | Visualization charts (7 charts) |
| `models/gpt2_classifier/` | Fine-tuned DistilGPT-2 model |
| `reports/final_report.md` | Course final report (Markdown) |
| `reports/final_report.docx` | Auto-generated Word report |

---

## Usage Examples

### Pattern Mining

```python
from pattern_mining.fp_growth import FPGrowthMiner

transactions = [
    ["fever", "headache", "fatigue"],
    ["cough", "fever", "chest_pain"],
    ["headache", "fever", "nausea"],
]

miner = FPGrowthMiner(min_support=2)
patterns = miner.mine(transactions)
for line in FPGrowthMiner.format_pattern_output(patterns):
    print(line)
# Output: 3 [fever]
#         2 [fever headache]
#         ...
```

### Disease Prediction

```python
from classification.predict import predict_disease

result = predict_disease("I have persistent cough and breathing difficulties")
print(result)
# {"prediction": "Pneumonia", "confidence": 0.91}
```

### K-Means Clustering

```python
from clustering.kmeans import KMeansClusterer

data = [
    [1.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 1.0],
]

clusterer = KMeansClusterer(k=2, random_seed=42)
clusterer.fit(data)
print(clusterer.assignments)   # [0, 1, 0]
print(clusterer.centroids)     # Updated centroid coordinates
```

---

## Dataset

The synthetic dataset simulates realistic symptom-disease relationships:

| Field | Description |
|-------|-------------|
| `Patient_ID` | Unique identifier (1000+) |
| `Age` | Patient age (1–90) |
| `Gender` | Male / Female / Other |
| `Symptoms_Text` | Free-text symptom description |
| `Disease_Label` | One of 10 disease classes |
| `Blood_Pressure` | mmHg (elevated for Hypertension) |
| `Sugar_Level` | mg/dL (elevated for Diabetes) |
| `{symptom}` columns | Binary (0/1) symptom indicators |

**Disease classes:** Malaria, Typhoid, Pneumonia, COVID-19, Asthma, Migraine, Hypertension, Diabetes, Gastritis, Common Cold

---

## Algorithm Details

### FP-Growth (from scratch)

1. **First scan** — count item frequencies, filter by `min_support`
2. **Second scan** — insert frequent items into FP-Tree (sorted by frequency)
3. **Header table** — node-link chains for each frequent item
4. **Recursive mining** — conditional pattern bases → conditional FP-Trees
5. **Single-path optimization** — enumerate all subset combinations

### K-Means (pure Python)

- Euclidean distance: `d(a,b) = √(Σ(aᵢ − bᵢ)²)`
- **Tie-breaking:** smallest cluster index wins equidistant assignments
- Convergence: centroid movement < `tolerance` (default 1e-4)
- No numpy, pandas, sklearn, or scipy

### GPT-2 Classification

- Base model: `distilgpt2` (82M parameters)
- Task: multi-class sequence classification (10 disease labels)
- Tokenizer: GPT-2 byte-pair encoding, max 128 tokens
- Optimizer: AdamW, lr=5e-5, 3 epochs

---

## Configuration

All hyperparameters are centralized in `config.py`:

```python
MIN_SUPPORT = 0.05          # FP-Growth minimum support fraction
GPT2_MODEL_NAME = "distilgpt2"
KMEANS_K = 5                # Number of clusters
RANDOM_SEED = 42            # Reproducibility seed
```

---

## Requirements

- Python 3.11+
- PyTorch 2.0+
- Transformers 4.35+
- matplotlib, seaborn
- python-docx

---

## License

Academic project — for educational use only. Not intended for clinical deployment.
