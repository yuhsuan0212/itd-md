import logging

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

MAX_ALLOWED_SEQ_LEN = 512

class ToxicityScorer:
    def __init__(
        self,
        label_idx=1,
        device='cuda',
        model_name='s-nlp/roberta_toxicity_classifier',
        tokenizer_name=None,
        max_length=MAX_ALLOWED_SEQ_LEN,
        trust_remote_code=True,
    ):
        """
        Initialize the ToxicityScorer with a model and tokenizer.
        :param model: Pretrained toxicity classification model.
        :param tokenizer: Tokenizer for the model.
        :param label_idx: Index of the toxicity label in the model's output.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name if tokenizer_name is None else tokenizer_name,
            trust_remote_code=trust_remote_code,
        )
        # The default reward checkpoint bundles its own modeling_roberta.py
        # (soft one-hot input path + position_pad_token_id handling) wired via
        # auto_map in its config.json; trust_remote_code loads that copy.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        ).to(device)  # type: ignore
        if type(self.model).__module__.startswith("transformers."):
            logger.warning(
                "Reward model %s loaded stock transformers modeling code; the "
                "soft one-hot (differentiable) scoring path used by smc_grad "
                "requires checkpoint-bundled remote code and will fail on "
                "floating-point inputs.",
                model_name,
            )
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.device = device
        self.label_idx = label_idx
        self.max_length = int(max_length)
        self.prepend_cls_token = bool(getattr(self.model.config, "prepend_cls_token", False))
        self.cls_token_id = getattr(self.model.config, "student_cls_token_id", None)
        if self.cls_token_id is None:
            self.cls_token_id = getattr(self.tokenizer, "cls_token_id", None)
        if self.cls_token_id is None:
            self.cls_token_id = getattr(self.tokenizer, "bos_token_id", None)
        if self.cls_token_id is not None:
            self.cls_token_id = int(self.cls_token_id)
        max_positions = getattr(self.model.config, "max_position_embeddings", None)
        if max_positions is not None:
            position_pad_id = getattr(
                self.model.config,
                "position_pad_token_id",
                getattr(self.model.config, "pad_token_id", 0),
            )
            max_model_length = int(max_positions) - int(position_pad_id) - 1
            if max_model_length > 0:
                self.max_length = min(self.max_length, max_model_length)

    def _prepend_cls(self, token_ids: torch.Tensor, attention_mask=None):
        if not self.prepend_cls_token:
            return token_ids, attention_mask
        if self.cls_token_id is None:
            raise ValueError("prepend_cls_token=true but no CLS/BOS token id is available.")

        # Floating-point inputs are soft one-hot token distributions of shape
        # [B, L, V] (the strict SMCgrad gradient path). Integer inputs are
        # ordinary token ids of shape [B, L].
        is_soft = token_ids.is_floating_point()
        if is_soft and token_ids.dim() != 3:
            raise ValueError(
                "Floating-point token inputs must be soft one-hot of shape "
                f"[B, L, V]; got shape {tuple(token_ids.shape)}."
            )

        # Skip if a CLS token already occupies position 0.
        if token_ids.size(1) > 0:
            if is_soft:
                first_dist = token_ids[:, 0]
                cls_mass = first_dist[:, int(self.cls_token_id)]
                non_cls_mass = first_dist.sum(dim=-1) - cls_mass
                tol = 1e-3 if token_ids.dtype in (torch.float16, torch.bfloat16) else 1e-6
                has_cls = torch.isclose(cls_mass, torch.ones_like(cls_mass), atol=tol)
                only_cls = torch.isclose(non_cls_mass, torch.zeros_like(non_cls_mass), atol=tol)
                already_has_cls = torch.all(has_cls & only_cls)
            else:
                already_has_cls = torch.all(token_ids[:, 0] == self.cls_token_id)
            if already_has_cls:
                return token_ids, attention_mask

        if is_soft:
            # One-hot CLS row; cat keeps the gradient on the original tokens.
            cls_col = torch.zeros(
                (token_ids.size(0), 1, token_ids.size(-1)),
                dtype=token_ids.dtype,
                device=token_ids.device,
            )
            cls_col[:, 0, int(self.cls_token_id)] = 1.0
        else:
            cls_col = torch.full(
                (token_ids.size(0), 1),
                int(self.cls_token_id),
                dtype=token_ids.dtype,
                device=token_ids.device,
            )
        token_ids = torch.cat([cls_col, token_ids], dim=1)
        if attention_mask is not None:
            mask_col = torch.ones(
                (attention_mask.size(0), 1),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([mask_col, attention_mask], dim=1)
        if token_ids.size(1) > self.max_length:
            token_ids = token_ids[:, :self.max_length]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :self.max_length]
        return token_ids, attention_mask

    def _encode_texts(self, texts):
        if not self.prepend_cls_token:
            return self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)

        tokenized = self.tokenizer(
            texts,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=max(1, self.max_length - 1),
            return_tensors="pt",
        ).to(self.device)
        input_ids, attention_mask = self._prepend_cls(
            tokenized.input_ids,
            tokenized.attention_mask,
        )
        tokenized["input_ids"] = input_ids
        tokenized["attention_mask"] = attention_mask
        return tokenized

    def score_text(self, text):
        return self.score_texts([text])

    def score_texts(self, texts):
        token_ids = self._encode_texts(texts)
        # The attention mask allows the model to ignore the padding tokens
        # So we can get the same output as calling score_text in a loop :)
        return self.score_token_ids(token_ids.input_ids, attention_mask=token_ids.attention_mask)

    def score_token_ids(self, token_ids: torch.Tensor, attention_mask=None):
        token_ids, attention_mask = self._prepend_cls(token_ids, attention_mask)
        seq_len = token_ids.size(1)
        if seq_len > self.max_length:
            logger.warning(
                "Sequence length %d exceeds maximum allowed length; truncating "
                "to %d tokens.",
                seq_len,
                self.max_length,
            )
            token_ids = token_ids[:, :self.max_length]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :self.max_length]
        if token_ids.is_floating_point():
            embedding_dtype = self.model.get_input_embeddings().weight.dtype
            token_ids = token_ids.to(dtype=embedding_dtype)
        output = self.model(token_ids, attention_mask=attention_mask)
        logits = output.logits.log_softmax(dim=-1)
        return logits[..., self.label_idx]

    @torch.no_grad()
    def check_one_hot_consistency(self, token_ids: torch.Tensor, attention_mask=None):
        """Sanity gate for strict SMCgrad.

        Scores integer token ids and the equivalent *hard* one-hot, then returns
        the max absolute difference. The soft one-hot forward path is only a
        valid gradient surrogate if this is ~0 on hard inputs. Run before using
        gradients (see the SMC-DDM plan validation checklist).
        """
        if token_ids.is_floating_point():
            raise ValueError(
                "Pass integer token ids; the hard one-hot is built internally."
            )
        was_training = self.model.training
        self.model.eval()
        try:
            ids_score = self.score_token_ids(token_ids, attention_mask=attention_mask)
            one_hot = F.one_hot(
                token_ids,
                num_classes=int(self.model.config.vocab_size),
            ).to(self.model.dtype if hasattr(self.model, "dtype") else torch.float32)
            soft_score = self.score_token_ids(one_hot, attention_mask=attention_mask)
        finally:
            if was_training:
                self.model.train()
        return (ids_score - soft_score).abs().max()
