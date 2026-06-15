"""
Disease prediction inference module.

Provides the predict_disease() function for classifying free-text
symptom descriptions using a fine-tuned GPT-2 model.
"""

import json
import logging
import re
import string
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class DiseasePredictor:
    """
    Inference wrapper for the fine-tuned GPT-2 disease classifier.

    Example:
        predictor = DiseasePredictor(model_dir="outputs/models/gpt2_classifier")
        result = predictor.predict_disease("I have fever and chills")
        # {"prediction": "Malaria", "confidence": 0.87}
    """

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.tokenizer = None
        self.model = None
        self.id2label: Dict[int, str] = {}
        self._loaded = False

    def load(self) -> None:
        """Load model, tokenizer, and label mappings from disk."""
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_dir}. "
                "Run train_gpt2.py first."
            )

        with open(self.model_dir / "label_mappings.json") as fh:
            mappings = json.load(fh)
        self.id2label = {int(k): v for k, v in mappings["id2label"].items()}

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir)
        )
        self.model.eval()
        self._loaded = True
        logger.info("DiseasePredictor loaded from %s", self.model_dir)

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize input text (lowercase, remove punctuation)."""
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def predict_disease(self, text: str) -> Dict[str, object]:
        """
        Classify a symptom description into a disease category.

        Args:
            text: Free-text symptom description.

        Returns:
            Dictionary with keys:
                - prediction: Predicted disease label (str)
                - confidence: Softmax probability of top class (float)
                - all_probabilities: Dict[label → probability]
        """
        if not self._loaded:
            self.load()

        cleaned = self.clean_text(text)
        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1).squeeze()

        top_idx = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[top_idx].item())

        all_probs = {
            self.id2label[i]: round(float(probabilities[i].item()), 4)
            for i in range(len(self.id2label))
        }

        return {
            "prediction": self.id2label[top_idx],
            "confidence": round(confidence, 4),
            "all_probabilities": all_probs,
        }

    def predict_batch(
        self,
        texts: List[str],
        true_labels: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Classify a batch of symptom descriptions.

        Args:
            texts:        List of symptom texts.
            true_labels:  Optional ground-truth labels for comparison.

        Returns:
            List of prediction dictionaries (with optional true_label field).
        """
        results = []
        for i, text in enumerate(texts):
            result = self.predict_disease(text)
            if true_labels:
                result["true_label"] = true_labels[i]
                result["correct"] = result["prediction"] == true_labels[i]
            results.append(result)
        return results


def predict_disease(text: str, model_dir: Optional[Path] = None) -> Dict[str, object]:
    """
    Module-level convenience function for single-text prediction.

    Args:
        text:      Symptom description string.
        model_dir: Path to saved model (defaults to config.MODEL_DIR).

    Returns:
        {"prediction": str, "confidence": float}
    """
    if model_dir is None:
        from config import MODEL_DIR
        model_dir = MODEL_DIR

    predictor = DiseasePredictor(model_dir)
    result = predictor.predict_disease(text)
    return {"prediction": result["prediction"], "confidence": result["confidence"]}
