"""
Synthetic patient dataset generator.

Creates a realistic CSV with 1,000+ records spanning 10 disease classes
and 30+ symptom features.  Each record includes free-text symptom
descriptions suitable for GPT-2 fine-tuning and binary symptom columns
for FP-Growth / K-Means pipelines.
"""

import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Allow running as script from project root or data/ directory
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DISEASE_CLASSES,
    DISEASE_SYMPTOM_PROFILES,
    PATIENTS_CSV,
    RANDOM_SEED,
    SYMPTOM_VOCABULARY,
)

# Natural-language templates for symptom descriptions
TEMPLATES: List[str] = [
    "I have {symptoms}.",
    "Patient reports {symptoms}.",
    "Symptoms include {symptoms}.",
    "I am experiencing {symptoms}.",
    "Presenting with {symptoms}.",
    "Chief complaints: {symptoms}.",
    "The patient has {symptoms} for several days.",
    "I feel {symptoms}.",
]

GENDERS: List[str] = ["Male", "Female", "Other"]
NUM_PATIENTS: int = 1200


def _symptom_to_phrase(symptom: str) -> str:
    """Convert snake_case symptom token to readable phrase."""
    return symptom.replace("_", " ")


def _build_symptoms_text(symptoms: List[str]) -> str:
    """Build a natural-language symptom description from a symptom list."""
    phrases = [_symptom_to_phrase(s) for s in symptoms]
    if len(phrases) == 1:
        symptom_str = phrases[0]
    elif len(phrases) == 2:
        symptom_str = f"{phrases[0]} and {phrases[1]}"
    else:
        symptom_str = ", ".join(phrases[:-1]) + f", and {phrases[-1]}"
    template = random.choice(TEMPLATES)
    return template.format(symptoms=symptom_str)


def _sample_symptoms_for_disease(disease: str) -> List[str]:
    """
    Sample a realistic symptom set for a given disease label.

    Core profile symptoms appear with high probability; additional
    noise symptoms may be drawn from the global vocabulary.
    """
    profile = DISEASE_SYMPTOM_PROFILES.get(disease, [])
    selected: List[str] = []

    for symptom in profile:
        # 75 % chance each profile symptom is present
        if random.random() < 0.75:
            selected.append(symptom)

    # Guarantee at least two symptoms per record
    if len(selected) < 2 and profile:
        extras = random.sample(profile, min(2, len(profile)))
        selected = list(set(selected + extras))

    # Add 0–2 noise symptoms from outside the profile
    noise_pool = [s for s in SYMPTOM_VOCABULARY if s not in profile]
    num_noise = random.randint(0, 2)
    if noise_pool and num_noise:
        selected.extend(random.sample(noise_pool, min(num_noise, len(noise_pool))))

    return sorted(set(selected))


def _generate_vitals(disease: str) -> Tuple[float, float]:
    """
    Generate blood pressure and sugar level values influenced by disease.

    Returns (blood_pressure_mmHg, sugar_level_mg_dl).
    """
    if disease == "Hypertension":
        bp = random.uniform(140, 180)
    elif disease == "Diabetes":
        bp = random.uniform(110, 140)
    else:
        bp = random.uniform(90, 130)

    if disease == "Diabetes":
        sugar = random.uniform(180, 350)
    else:
        sugar = random.uniform(70, 140)

    return round(bp, 1), round(sugar, 1)


def generate_patient(patient_id: int) -> Dict:
    """Generate a single synthetic patient record."""
    disease = random.choice(DISEASE_CLASSES)
    symptoms = _sample_symptoms_for_disease(disease)
    age = random.randint(1, 90)
    gender = random.choice(GENDERS)
    bp, sugar = _generate_vitals(disease)

    record: Dict = {
        "Patient_ID": patient_id,
        "Age": age,
        "Gender": gender,
        "Symptoms_Text": _build_symptoms_text(symptoms),
        "Disease_Label": disease,
        "Blood_Pressure": bp,
        "Sugar_Level": sugar,
    }

    # Binary symptom indicator columns
    for symptom in SYMPTOM_VOCABULARY:
        record[symptom] = 1 if symptom in symptoms else 0

    return record


def generate_dataset(num_patients: int = NUM_PATIENTS) -> List[Dict]:
    """Generate the full patient dataset."""
    random.seed(RANDOM_SEED)
    return [generate_patient(1000 + i) for i in range(num_patients)]


def save_dataset(records: List[Dict], output_path: Path) -> None:
    """Write patient records to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("No records to save.")

    fieldnames = list(records[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved {len(records)} patient records to {output_path}")


def main() -> None:
    """Entry point: generate and persist the synthetic dataset."""
    records = generate_dataset(NUM_PATIENTS)
    save_dataset(records, PATIENTS_CSV)

    # Print distribution summary
    from collections import Counter
    dist = Counter(r["Disease_Label"] for r in records)
    print("\nDisease distribution:")
    for disease, count in sorted(dist.items()):
        print(f"  {disease}: {count}")


if __name__ == "__main__":
    main()
