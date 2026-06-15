<div align="center">

# 电子科技大学
## UNIVERSITY OF ELECTRONIC SCIENCE AND TECHNOLOGY OF CHINA

<br><br>

# 总结报告
## FINAL REPORT

<br><br>

**Course:** Data Science and Application — Spring 2026  
**Instructor:** Prof. Li Xiaoyu  
**Due Date:** June 30, 23:59 (Beijing Time)

<br><br>

| | |
|:---|:---|
| **COURSE NAME:** | DATA SCIENCE AND APPLICATION |
| **TEACHER NAME:** | PROF. LI XIAOYU |
| **TITLE:** | HEALTHCARE SYMPTOM AND DISEASE ANALYSIS SYSTEM USING PATTERN MINING, DEEP LEARNING, AND CLUSTERING |
| **GROUP NAME:** | *[Fill in group name]* |
| **LEADER STUDENT ID:** | *[Fill in leader ID]* |

<br>

**Algorithms selected for TA review:**

| Part | Algorithm | Source File |
|------|-----------|-------------|
| Part 1 – Pattern Mining | FP-Growth (+ closed & maximal post-processing) | `code/pattern_mining.py` |
| Part 2 – Text Classification | DistilGPT-2 fine-tuning | `code/Text_classification.py` |
| Part 3 – Cluster Analysis | K-Means (pure Python) | `code/cluster_analysis.py` |

<br>

**Group roles** *(update before submission)*:

| Member | Student ID | Role |
|--------|------------|------|
| *[Name]* | *[ID]* | Part 1 – FP-Growth implementation & pattern analysis |
| *[Name]* | *[ID]* | Part 2 – GPT-2 fine-tuning & evaluation |
| *[Name]* | *[ID]* | Part 3 – K-Means clustering & report writing |

</div>

---

<div align="center">

## Table of Contents

</div>

1. [Introduction](#1-introduction)
   - [1.1 Project Aim and Objectives:](#11-project-aim-and-objectives)
   - [1.2 Topic and Classification Problem:](#12-topic-and-classification-problem)
2. [Healthcare Analysis Using Machine Learning and Deep Learning:](#2-healthcare-analysis-using-machine-learning-and-deep-learning)
   - [2.1 Pattern Mining (FP-Growth):](#21-pattern-mining-fp-growth)
   - [2.2 Text Classification (DistilGPT-2):](#22-text-classification-distilgpt-2)
   - [2.3 Cluster Analysis (K-Means):](#23-cluster-analysis-k-means)
3. [Methodology](#3-methodology)
   - [3.1 Flow Diagram](#31-flow-diagram)
   - [3.2 Data Collection and Preprocessing](#32-data-collection-and-preprocessing)
   - [3.3 Feature Extraction](#33-feature-extraction)
   - [3.4 Algorithm Implementation](#34-algorithm-implementation)
   - [3.5 Model Training](#35-model-training)
   - [3.6 Evaluation](#36-evaluation)
4. [Results](#4-results)
   - [4.1 Pattern Mining Results](#41-pattern-mining-results)
   - [4.2 Text Classification Results](#42-text-classification-results)
   - [4.3 Cluster Analysis Results](#43-cluster-analysis-results)
5. [Analysis and Discussion](#5-analysis-and-discussion)
   - [5.1 Understanding of Data Mining Methods](#51-understanding-of-data-mining-methods)
   - [5.2 Application in Healthcare and Related Fields](#52-application-in-healthcare-and-related-fields)
6. [Conclusion](#6-conclusion)

---

## 1. Introduction

This report documents the final project for **Data Science and Application (Spring 2026)**. The project gives hands-on experience with three core data mining techniques introduced in class: **frequent pattern mining**, **text classification with GPT-2**, and **K-Means cluster analysis**. All three parts are applied to a unified healthcare analytics topic — analysing patient symptom data to discover patterns, classify diseases from text, and group patients by clinical profile.

### 1.1 Project Aim and Objectives:

The course aim is to foster a deeper understanding of data mining algorithms through direct implementation. Our specific objectives are:

1. **Part 1:** Implement FP-Growth from scratch to mine frequent, closed, and maximal patterns from transaction-format symptom data, producing output in the course-specified format.
2. **Part 2:** Define and solve a medical text classification problem — predicting disease labels from free-text symptom descriptions using a fine-tuned DistilGPT-2 model.
3. **Part 3:** Implement K-Means in pure Python (no numpy/pandas/sklearn) with Euclidean distance and smallest-index tie-breaking, accepting course-format input with user-provided initial centroids.
4. **Integration:** Combine all three parts in a full pipeline (`main.py`) with evaluation, visualisation, and reproducible configuration.

### 1.2 Topic and Classification Problem:

**Topic:** Healthcare Symptom and Disease Analysis (distinct from sentiment analysis or other group topics).

**Text classification problem:** Given a patient's free-text symptom description, assign one of **10 disease categories**:

| Class | Example Symptoms |
|-------|-----------------|
| Malaria | fever, chills, sweating, body pain |
| Typhoid | fever, abdominal pain, constipation, rash |
| Pneumonia | cough, chest pain, difficulty breathing |
| COVID-19 | fever, cough, loss of taste/smell |
| Asthma | wheezing, shortness of breath, cough |
| Migraine | headache, nausea, blurred vision |
| Hypertension | headache, dizziness, elevated blood pressure |
| Diabetes | frequent urination, thirst, weight loss |
| Gastritis | abdominal pain, nausea, heartburn |
| Common Cold | runny nose, sneezing, sore throat |

**Input:** Free-text symptom description (question, phrase, or paragraph).  
**Output:** Predicted disease label and confidence score.

---

## 2. Healthcare Analysis Using Machine Learning and Deep Learning:

Each part of the project addresses a different analytical question on the same healthcare dataset.

### 2.1 Pattern Mining (FP-Growth):

Association rule mining discovers itemsets that co-occur frequently in transactions. Each patient record is converted to a **transaction** — a list of present symptoms. We implement **FP-Growth** (not Apriori) because it compresses transactions into an FP-Tree and mines patterns without costly candidate generation.

Post-processing stages derive:

- **Closed patterns** — no proper superset has the same support.
- **Maximal patterns** — no frequent proper superset exists.

### 2.2 Text Classification (DistilGPT-2):

Pre-trained language models capture semantic relationships in text. **DistilGPT-2** (82M parameters) is fine-tuned for multi-class sequence classification. A classification head replaces the language-modelling head, and the network is trained end-to-end on labelled symptom descriptions using the Hugging Face `Trainer` API.

### 2.3 Cluster Analysis (K-Means):

**K-Means** partitions patients into *k* groups by iteratively assigning each point to its nearest centroid and updating centroids as cluster means. Our implementation uses only native Python (lists, loops, `math.sqrt`) as required by the course. Tie-breaking assigns equidistant points to the **smallest-indexed** cluster.

---

## 3. Methodology

### 3.1 Flow Diagram

```mermaid
flowchart TD
    A[Start] --> B[Load / Generate patients.csv]
    B --> C[Preprocessing]
    C --> D[Part 1: FP-Growth Mining]
    C --> E[Part 2: GPT-2 Classification]
    C --> F[Part 3: K-Means Clustering]
    D --> D1[Frequent Patterns]
    D --> D2[Closed Patterns]
    D --> D3[Maximal Patterns]
    E --> E1[Fine-tune DistilGPT-2]
    E1 --> E2[Evaluate on Test Set]
    F --> F1[Assign Cluster Labels]
    D1 --> G[Visualisation & Report]
    E2 --> G
    F1 --> G
    G --> H[End]
```

**Course submission entry points** (stdin/stdout I/O):

| Part | Script | Run Command |
|------|--------|-------------|
| 1 | `code/pattern_mining.py` | `python pattern_mining.py < input.txt` |
| 2 | `code/Text_classification.py` | `echo "symptoms..." \| python Text_classification.py` |
| 3 | `code/cluster_analysis.py` | `python cluster_analysis.py < input.txt` |

### 3.2 Data Collection and Preprocessing

**Dataset:** 1,200 synthetic patient records (`data/patients.csv`) with realistic symptom–disease profiles defined in `config.DISEASE_SYMPTOM_PROFILES`. Generated automatically if missing.

| Field | Description |
|-------|-------------|
| `Patient_ID` | Unique identifier |
| `Age`, `Gender` | Demographics |
| `Symptoms_Text` | Free-text for GPT-2 (Part 2) |
| `Disease_Label` | Ground-truth class (10 categories) |
| `Blood_Pressure`, `Sugar_Level` | Numeric vitals |
| Binary symptom columns | 35 symptoms for mining/clustering |

**Preprocessing** (`preprocessing/data_cleaning.py`):

- Load CSV, normalise text (lowercase, strip whitespace).
- 80/20 train–test split (`random_seed = 42`) for classification.

### 3.3 Feature Extraction

| Pipeline | Representation |
|----------|---------------|
| Part 1 (mining) | Transaction: list of present symptom tokens per patient |
| Part 2 (GPT-2) | Tokenised `Symptoms_Text`, max 128 tokens, GPT-2 BPE |
| Part 3 (clustering) | 9-D vector: 7 binary symptoms + 2 numeric vitals |

### 3.4 Algorithm Implementation

#### Part 1 – FP-Growth (`pattern_mining/fp_growth.py`)

1. **First scan:** Count item frequencies; filter below `min_support`.
2. **Second scan:** Insert frequent items into FP-Tree (sorted by frequency, then alphabetically).
3. **Header table:** Node-link chains for each frequent item.
4. **Recursive mining:** Conditional pattern bases → conditional FP-Trees.
5. **Single-path optimisation:** Enumerate all subset combinations when tree is a single path.

**Closed patterns** (`closed_patterns.py`): Pattern *P* is closed iff no superset *Q ⊃ P* has the same support.

**Maximal patterns** (`maximal_patterns.py`): Pattern *P* is maximal iff no superset *Q ⊃ P* is frequent.

**Course I/O verified against official samples:**

```text
# Sample 1 input                          # Sample 1 output (excerpt)
2                                       3 [C]
B A C E D                               2 [A C]
A C                                     ...
C B D
```

#### Part 2 – DistilGPT-2 Classification (`classification/train_gpt2.py`, `predict.py`)

1. Load pre-trained `distilgpt2` weights.
2. Add 10-class classification head.
3. Tokenise texts; fine-tune with cross-entropy loss and AdamW.
4. Inference: softmax over logits → predicted label + confidence.

#### Part 3 – K-Means (`code/cluster_analysis.py`, `clustering/kmeans.py`)

```
d(a, b) = √( Σ (aᵢ − bᵢ)² )
```

1. Read *N* points and *k* **initial centroids from input** (course format).
2. **Assign:** Each point → nearest centroid (tie → smallest index).
3. **Update:** Centroids = mean of assigned points.
4. **Repeat** until centroids stabilise.

**Course sample verified:** Input with 10 points, k=2 → output `1 0 0 1 0 0 1 0 1 1`.

### 3.5 Model Training

| Parameter | Value |
|-----------|-------|
| Base model | `distilgpt2` |
| Labels | 10 disease classes |
| Max sequence length | 128 |
| Train/test split | 80% / 20% |
| Batch size | 8 |
| Learning rate | 5e-5 |
| Epochs | 3 |
| FP-Growth min support | 5% (≥ 50 transactions) |
| K-Means clusters (healthcare pipeline) | k = 5 |

### 3.6 Evaluation

| Part | Metrics |
|------|---------|
| Pattern mining | Support counts; qualitative alignment with disease profiles |
| Text classification | Accuracy, precision, recall, F1 (macro + per-class); confusion matrix |
| Cluster analysis | Cluster sizes; dominant-feature interpretation; course sample correctness |

---

## 4. Results

### 4.1 Pattern Mining Results

On 1,200 patient transactions (min_support ≥ 50):

| Metric | Value |
|--------|-------|
| Frequent patterns | 373 |
| Closed patterns | 373 |
| Maximal patterns | 173 |

**Top frequent patterns:**

| Support | Pattern |
|--------:|---------|
| 919 | fatigue |
| 527 | headache |
| 444 | fever |
| 402 | fatigue, headache |
| 362 | cough |

**Representative maximal patterns:**

| Support | Pattern |
|--------:|---------|
| 123 | abdominal_pain, fatigue, loss_of_appetite |
| 114 | confusion, fatigue, fever |
| 79 | chest_pain, cough, difficulty_breathing, fatigue |

Patterns align with clinical intuition: respiratory (cough + difficulty_breathing), COVID-19 (loss_of_taste), gastrointestinal (abdominal_pain + loss_of_appetite).

### 4.2 Text Classification Results

Evaluated on **240 test samples** (20% hold-out):

| Metric | Value |
|--------|------:|
| Accuracy | 0.9458 |
| Macro Precision | 0.9439 |
| Macro Recall | 0.9466 |
| Macro F1 | 0.9438 |

**Per-class F1 scores:**

| Disease | Precision | Recall | F1 |
|---------|----------:|-------:|---:|
| Common Cold | 1.000 | 1.000 | 1.000 |
| Diabetes | 1.000 | 1.000 | 1.000 |
| Pneumonia | 1.000 | 0.880 | 0.936 |
| COVID-19 | 0.885 | 1.000 | 0.939 |
| Migraine | 0.800 | 0.941 | 0.865 |

See `outputs/confusion_matrix.png` and `outputs/prediction_results.png` for visual summaries.

### 4.3 Cluster Analysis Results

K-Means (k=5) on healthcare feature vectors:

| Cluster Label | Patients | Dominant Features |
|---------------|--------:|-------------------|
| Respiratory Disease Group | 367 | cough, difficulty_breathing, chest_pain |
| Chronic Disease Group | 295 | blood_pressure, sugar_level, blurred_vision |
| Fever-Based Disease Group | 212 | fever, chills, sweating |
| General Symptom Group | 197 | fatigue, headache, nausea |
| Gastrointestinal Group | 129 | abdominal_pain, nausea, vomiting |

See `outputs/cluster_assignments.png` and `outputs/cluster_size_distribution.png`.

---

## 5. Analysis and Discussion

### 5.1 Understanding of Data Mining Methods

**Pattern mining** reveals *associations* without labels. FP-Growth efficiently handles the sparse, high-dimensional symptom space. Closed patterns eliminate redundant sub-patterns; maximal patterns give the most compact summary. Limitation: support-based mining does not imply causation — co-occurrence ≠ clinical causality.

**Text classification** leverages transfer learning: pre-trained language models encode general linguistic structure; fine-tuning adapts this to medical symptom language with limited labelled data. DistilGPT-2 balances accuracy and training cost. Limitation: 94.6% accuracy on synthetic data may not generalise to noisy real clinical notes.

**K-Means clustering** discovers *structure* without labels. It is simple, interpretable, and satisfies the course constraint of pure Python implementation. Limitation: requires pre-specifying *k*, assumes spherical clusters, and is sensitive to feature scaling.

Together, the three methods form a complete analytics workflow: **discover** (mining), **predict** (classification), **group** (clustering).

### 5.2 Application in Healthcare and Related Fields

These techniques apply directly to healthcare informatics and adjacent domains:

| Application | Technique | Example Use Case |
|-------------|-----------|-----------------|
| Clinical decision support | Text classification | Triage chatbots suggesting likely conditions from symptom descriptions |
| Epidemiology | Pattern mining | Detect emerging symptom co-occurrence patterns during outbreaks |
| Population health | Clustering | Segment patients for targeted screening programmes |
| Pharmacovigilance | Pattern mining | Find adverse drug reaction symptom combinations |
| Hospital operations | Clustering | Group patients by acuity for resource allocation |

In our field of interest (health data science / biomedical informatics), this project demonstrates how classical data mining and modern deep learning complement each other. Pattern mining supports hypothesis generation; classification supports automated labelling; clustering supports unsupervised patient stratification. **This system is for educational use only** and must not be deployed for clinical diagnosis without regulatory validation, real-world data, and clinician oversight.

---

## 6. Conclusion

We successfully implemented all three course-required components:

1. **FP-Growth** frequent, closed, and maximal pattern mining — verified against official course samples.
2. **DistilGPT-2** disease classification — 94.58% accuracy on held-out test data across 10 medical categories.
3. **Pure-Python K-Means** — verified against the official 10-point, k=2 cluster sample.

The project deepened our understanding of how association rule mining, transformer-based NLP, and iterative clustering each address different questions in healthcare data analysis. Future work includes real de-identified clinical datasets, association rules with confidence/lift, and larger language models.

---

<div align="center">

**Submission checklist**

- [ ] Fill in group name, member names, and student IDs on cover page
- [ ] Export this report as PDF or Word (`reports/final_report.pdf`)
- [ ] Zip as `groupname_leaderID.zip` with structure below
- [ ] Email to TA before **June 30, 23:59 Beijing Time**

```text
groupname_leaderID/
└── code/
    ├── pattern_mining.py
    ├── Text_classification.py
    ├── cluster_analysis.py
    └── final_report.pdf
```

*Include supporting modules (pattern_mining/, classification/, etc.) if TA requires full runnable project.*

*End of Report*

</div>
