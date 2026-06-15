"""
GPT-2 fine-tuning pipeline for disease classification.

Fine-tunes a DistilGPT-2 model for multi-class sequence classification
on free-text symptom descriptions.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


class SymptomDataset(Dataset):
    """PyTorch Dataset wrapping tokenized symptom texts and disease labels."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class GPT2ClassifierTrainer:
    """
    Manages GPT-2 fine-tuning for disease classification.

    Workflow:
        1. Load and tokenize symptom texts
        2. Fine-tune DistilGPT-2 with a classification head
        3. Save model + tokenizer to disk
    """

    def __init__(
        self,
        model_name: str = "distilgpt2",
        num_labels: int = 10,
        max_length: int = 128,
        output_dir: Optional[Path] = None,
        random_seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.output_dir = Path(output_dir) if output_dir else Path("outputs/models/gpt2_classifier")
        self.random_seed = random_seed

        self.tokenizer = None
        self.model = None
        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}

    def _build_label_maps(self, labels: List[str]) -> None:
        """Create bi-directional label ↔ integer ID mappings."""
        unique_labels = sorted(set(labels))
        self.label2id = {label: idx for idx, label in enumerate(unique_labels)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}

    def load_model(self) -> None:
        """Load pre-trained tokenizer and classification model."""
        import os
        # Cache models inside the project directory for portability
        cache_dir = str(self.output_dir.parent / "hf_cache")
        os.makedirs(cache_dir, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, cache_dir=cache_dir
        )
        # GPT-2 has no pad token by default; use EOS token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
            cache_dir=cache_dir,
        )
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def train(
        self,
        train_texts: List[str],
        train_labels: List[str],
        eval_texts: Optional[List[str]] = None,
        eval_labels: Optional[List[str]] = None,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        num_epochs: int = 3,
        warmup_steps: int = 100,
    ) -> None:
        """
        Fine-tune the model on symptom text → disease label pairs.

        Args:
            train_texts:   Training symptom descriptions.
            train_labels:  Corresponding disease labels.
            eval_texts:    Optional validation texts.
            eval_labels:   Optional validation labels.
            batch_size:    Training batch size.
            learning_rate: AdamW learning rate.
            num_epochs:    Number of training epochs.
            warmup_steps:  LR warmup steps.
        """
        self._build_label_maps(train_labels)
        self.load_model()

        train_label_ids = [self.label2id[l] for l in train_labels]
        train_dataset = SymptomDataset(
            train_texts, train_label_ids, self.tokenizer, self.max_length
        )

        eval_dataset = None
        if eval_texts and eval_labels:
            eval_label_ids = [self.label2id[l] for l in eval_labels]
            eval_dataset = SymptomDataset(
                eval_texts, eval_label_ids, self.tokenizer, self.max_length
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(self.output_dir / "checkpoints"),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            weight_decay=0.01,
            logging_steps=50,
            eval_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=bool(eval_dataset),
            seed=self.random_seed,
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        logger.info("Starting GPT-2 fine-tuning for %d epochs...", num_epochs)
        trainer.train()

        # Save final model and tokenizer
        self.save_model()
        logger.info("Training complete. Model saved to %s", self.output_dir)

    def save_model(self) -> None:
        """Persist model weights, tokenizer, and label maps."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(self.output_dir))
        self.tokenizer.save_pretrained(str(self.output_dir))

        # Save label mappings as JSON for inference
        import json
        mappings = {"label2id": self.label2id, "id2label": self.id2label}
        with open(self.output_dir / "label_mappings.json", "w") as fh:
            json.dump(mappings, fh, indent=2)

        logger.info("Model artifacts saved to %s", self.output_dir)

    def load_saved_model(self, model_dir: Optional[Path] = None) -> None:
        """Load a previously fine-tuned model from disk."""
        model_dir = Path(model_dir) if model_dir else self.output_dir

        import json
        with open(model_dir / "label_mappings.json") as fh:
            mappings = json.load(fh)
        self.label2id = mappings["label2id"]
        self.id2label = {int(k): v for k, v in mappings["id2label"].items()}
        self.num_labels = len(self.label2id)

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir)
        )
        self.model.eval()
        logger.info("Loaded model from %s", model_dir)
