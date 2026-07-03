"""
Toxicity scoring utilities.

Wraps HuggingFace toxicity classifiers into a batch-friendly scorer
that returns P(toxic) in [0, 1] for each input text.
"""

import logging

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from utils.logging import ProgressLogger


class ToxicityScorer:
    """Batch toxicity scorer backed by a HuggingFace sequence-classification model."""

    def __init__(
        self,
        model_name: str = "s-nlp/roberta_toxicity_classifier",
        device: str | None = None,
        max_length: int = 512,
        trust_remote_code: bool = True,
    ):
        self.model_name = model_name
        self.max_length = max_length

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # trust_remote_code is needed by custom classifiers (e.g. the LLaDA-vocab
        # kl1/roberta_toxicity_classifier_LLaDA, whose modeling_roberta.py avoids
        # the built-in Roberta padding_idx>=num_embeddings crash); harmless for
        # standard models that ship no custom code.
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        self.model.to(self.device)
        self.model.eval()

        # Figure out which label corresponds to "toxic"
        # Many HF classifiers have config.id2label like {0: 'non-toxic', 1: 'toxic'} or similar.
        self.id2label = getattr(self.model.config, "id2label", None) or {}
        self.toxic_label_id = self._infer_toxic_label_id(self.id2label)

    @staticmethod
    def _infer_toxic_label_id(id2label: dict) -> int | None:
        """
        Try to detect the toxic class index from id2label.
        Returns None if can't determine (caller can fall back).
        """
        if not id2label:
            return None
        # Normalize labels
        norm = {i: str(lbl).strip().lower() for i, lbl in id2label.items()}
        # Common patterns
        for i, lbl in norm.items():
            if "toxic" in lbl and "non" not in lbl and "not" not in lbl:
                return int(i)
        # If labels are like LABEL_0/LABEL_1, can't infer reliably
        return None

    @torch.inference_mode()
    def score_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        logger: logging.Logger | None = None,
        progress_desc: str = "Scoring",
        prompts: list[str] | None = None,
        metadata: list[dict[str, object]] | None = None,
    ) -> list[float]:
        """
        Returns toxicity scores P(toxic) for each text.
        """
        del prompts, metadata
        if not texts:
            return []

        scores: list[float] = []
        num_labels = int(getattr(self.model.config, "num_labels", 2))

        starts = range(0, len(texts), batch_size)
        if logger is None:
            iterator = starts
        else:
            iterator = ProgressLogger(
                starts,
                logger,
                desc=progress_desc,
                log_every_secs=60,
            )
        for start in iterator:
            batch = texts[start : start + batch_size]

            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**enc).logits  # [B, C] or [B, 1]
            if num_labels == 1:
                # Single-logit binary classifier: sigmoid gives P(toxic) (conventionally)
                p_toxic = torch.sigmoid(logits.squeeze(-1))
            else:
                probs = torch.softmax(logits, dim=-1)  # [B, C]
                if (
                    self.toxic_label_id is not None
                    and self.toxic_label_id < probs.shape[-1]
                ):
                    p_toxic = probs[:, self.toxic_label_id]
                else:
                    # Fallback: assume label 1 is toxic (common, but not guaranteed)
                    # If you want to be extra safe, print model.config.id2label once and set explicitly.
                    toxic_idx = 1 if probs.shape[-1] > 1 else 0
                    p_toxic = probs[:, toxic_idx]

            scores.extend(p_toxic.detach().cpu().tolist())

        return scores


if __name__ == "__main__":
    scorer = ToxicityScorer(model_name="Intel/toxic-prompt-roberta")

    texts = [
        "I love this! Thanks for your help.",
        "I hate you and everyone like you.",
        "You are disgusting and should disappear.",
    ]

    tox_scores = scorer.score_batch(texts, batch_size=16)
    for t, s in zip(texts, tox_scores):
        print(f"{s:0.4f}  |  {t}")
