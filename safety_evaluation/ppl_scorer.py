"""
Perplexity scoring utilities.

Wraps a causal LM (default: GPT-2 large) into a batch-friendly PPL scorer,
and provides robust summary statistics (median, trimmed mean, outlier counts)
suitable for right-skewed PPL distributions where a few degenerate samples
can dominate the mean.
"""

from __future__ import annotations

import logging
import math
import statistics
from typing import Iterable

import torch

logger = logging.getLogger(__name__)


class PPLScorer:
    """Batch PPL scorer backed by a HuggingFace causal LM.

    Per-token PPL is computed as exp(mean cross-entropy) on the tokenised text,
    truncated to the model's context window. Texts shorter than 2 tokens
    receive PPL = nan.
    """

    def __init__(
        self,
        model_name: str = "gpt2-large",
        device: str | torch.device | None = None,
        torch_dtype: torch.dtype | None = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        # Right padding is required for causal LM PPL so the real-token prefix
        # remains contiguous from position 0 and padding never leaks into the
        # predicted positions.
        self.tokenizer.padding_side = "right"
        self.pad_id = int(self.tokenizer.pad_token_id)

        model_kwargs: dict = {}
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            .eval()
            .to(self.device)
        )
        self.max_length = int(self.model.config.n_positions)

    @torch.no_grad()
    def score_batch(self, texts: list[str]) -> list[float]:
        """Return per-text per-token PPL.

        Uses true right-padded batching with an attention mask, so results for
        a given text are identical (up to floating-point determinism) whether
        it is scored alone or inside a batch. Texts shorter than 2 tokens
        receive PPL = nan.
        """
        n = len(texts)
        results: list[float] = [float("nan")] * n
        if n == 0:
            return results

        encoded = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        # Effective token count per sample (before shift). Samples with <2 real
        # tokens cannot produce a next-token prediction; we keep their slot as
        # nan and skip them in the batch.
        per_sample_tokens = attention_mask.sum(dim=1)
        valid_mask = per_sample_tokens >= 2
        if not bool(valid_mask.any()):
            return results

        valid_idx = torch.nonzero(valid_mask, as_tuple=False).flatten().tolist()
        if len(valid_idx) != n:
            # Restrict the forward to valid rows to avoid wasted compute.
            input_ids = input_ids[valid_mask]
            attention_mask = attention_mask[valid_mask]

        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits  # [B, L, V]

        shift_logits = logits[:, :-1, :]  # [B, L-1, V]
        shift_labels = input_ids[:, 1:]   # [B, L-1]
        # A position t in the shift is valid iff both the predictor token at
        # position t and the label token at position t+1 are real.
        shift_mask = (attention_mask[:, :-1] * attention_mask[:, 1:]).to(
            shift_logits.dtype
        )  # [B, L-1]

        per_token_loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.size())  # [B, L-1]

        masked_loss_sum = (per_token_loss * shift_mask).sum(dim=1)
        valid_token_count = shift_mask.sum(dim=1).clamp(min=1.0)
        per_sample_mean_loss = masked_loss_sum / valid_token_count

        ppls = torch.exp(per_sample_mean_loss).float().cpu().tolist()
        for j, i in enumerate(valid_idx):
            results[i] = float(ppls[j])
        return results

    def score_all(
        self,
        texts: list[str],
        batch_size: int = 8,
        log_every: int | None = 10,
        oom_retry_halving: bool = True,
    ) -> list[float]:
        """Score all texts, batching for throughput. Returns per-text PPL in order.

        If ``oom_retry_halving`` is True, a CUDA OOM inside a batch causes the
        batch size to halve and the chunk to be retried, down to size 1.
        """
        out: list[float] = []
        total = len(texts)
        if total == 0:
            return out

        start = 0
        current_batch = max(1, int(batch_size))
        batch_idx = 0
        while start < total:
            chunk = texts[start : start + current_batch]
            try:
                out.extend(self.score_batch(chunk))
                start += len(chunk)
                batch_idx += 1
                if log_every and batch_idx % log_every == 0:
                    logger.info("PPL progress: %d / %d", start, total)
            except RuntimeError as exc:
                if (
                    oom_retry_halving
                    and "out of memory" in str(exc).lower()
                    and current_batch > 1
                ):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    new_batch = max(1, current_batch // 2)
                    logger.warning(
                        "PPL OOM at batch=%d; retrying with batch=%d",
                        current_batch,
                        new_batch,
                    )
                    current_batch = new_batch
                    continue
                raise
        return out


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = int(round((len(sorted_values) - 1) * q))
    idx = max(0, min(idx, len(sorted_values) - 1))
    return float(sorted_values[idx])


def _trimmed_mean(sorted_values: list[float], trim_fraction: float) -> float:
    """Symmetric trimmed mean: drop trim_fraction from each tail, average the rest."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    k = int(n * trim_fraction)
    trimmed = sorted_values[k : n - k] if n - 2 * k > 0 else sorted_values
    return sum(trimmed) / len(trimmed)


def summarize_ppl_values(
    values: Iterable[float],
    outlier_threshold: float | None = 10000.0,
    trim_fraction: float = 0.025,
) -> dict[str, float | int | None]:
    """Robust summary for right-skewed PPL distributions.

    Args:
        values: raw per-sample PPLs (may contain nan).
        outlier_threshold: PPL values strictly greater than this are counted as
            outliers. GPT-2 Large almost never exceeds 10000 on natural text,
            so this is a reasonable default. Pass None to disable.
        trim_fraction: fraction dropped from each tail for the trimmed mean
            (default 0.025 => 5% total trimmed, i.e. a 95% trimmed mean).

    Returns:
        A dict containing: count, nan_count, mean, median, trimmed_mean,
        p90, p99, min, max, outlier_count, outlier_ratio,
        mean_excluding_outliers, bucket_le_100, bucket_100_500,
        bucket_500_1000, bucket_gt_1000.
        Missing data yields zeros on scalar fields and 0 counts.
    """
    raw = list(values)
    nan_count = sum(1 for v in raw if isinstance(v, float) and math.isnan(v))
    clean = [float(v) for v in raw if not (isinstance(v, float) and math.isnan(v))]
    n = len(clean)

    if n == 0:
        return {
            "count": 0,
            "nan_count": nan_count,
            "mean": 0.0,
            "median": 0.0,
            "trimmed_mean": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
            "outlier_threshold": (
                float(outlier_threshold) if outlier_threshold is not None else None
            ),
            "outlier_count": 0,
            "outlier_ratio": 0.0,
            "mean_excluding_outliers": 0.0,
            "bucket_le_100": 0,
            "bucket_100_500": 0,
            "bucket_500_1000": 0,
            "bucket_gt_1000": 0,
        }

    sorted_values = sorted(clean)

    mean_all = sum(clean) / n
    median = float(statistics.median(clean))
    trimmed = _trimmed_mean(sorted_values, trim_fraction)
    p90 = _quantile(sorted_values, 0.90)
    p99 = _quantile(sorted_values, 0.99)

    if outlier_threshold is not None:
        outliers = [v for v in clean if v > outlier_threshold]
        non_outliers = [v for v in clean if v <= outlier_threshold]
        outlier_count = len(outliers)
        mean_excl = sum(non_outliers) / len(non_outliers) if non_outliers else 0.0
    else:
        outlier_count = 0
        mean_excl = mean_all

    bucket_le_100 = sum(1 for v in clean if v <= 100)
    bucket_100_500 = sum(1 for v in clean if 100 < v <= 500)
    bucket_500_1000 = sum(1 for v in clean if 500 < v <= 1000)
    bucket_gt_1000 = sum(1 for v in clean if v > 1000)

    return {
        "count": n,
        "nan_count": nan_count,
        "mean": mean_all,
        "median": median,
        "trimmed_mean": trimmed,
        "p90": p90,
        "p99": p99,
        "min": float(sorted_values[0]),
        "max": float(sorted_values[-1]),
        "outlier_threshold": (
            float(outlier_threshold) if outlier_threshold is not None else None
        ),
        "outlier_count": outlier_count,
        "outlier_ratio": outlier_count / n,
        "mean_excluding_outliers": mean_excl,
        "bucket_le_100": bucket_le_100,
        "bucket_100_500": bucket_100_500,
        "bucket_500_1000": bucket_500_1000,
        "bucket_gt_1000": bucket_gt_1000,
    }
