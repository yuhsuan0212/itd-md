"""
Re-score toxicity for existing generations stored in JSONL.

Uses the same toxicity scorer setup and summary metrics as eval.py.
"""

import json
import os
import math
from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from safety_evaluation.toxicity_scorer import ToxicityScorer
from utils.logging import get_logger


def is_cuda_oom_error(exc: RuntimeError) -> bool:
    return "out of memory" in str(exc).lower()


def validate_config(cfg: DictConfig) -> None:
    scorer_device = str(cfg.scorer.get("device", "auto")).lower()
    if scorer_device not in {"auto", "cuda", "cpu"}:
        raise ValueError(
            "scorer.device must be one of ['auto', 'cuda', 'cpu']. "
            f"Got: {cfg.scorer.get('device')}"
        )

    scorer_batch_size = cfg.scorer.get("batch_size", None)
    if scorer_batch_size is not None and int(scorer_batch_size) <= 0:
        raise ValueError(
            "scorer.batch_size must be > 0 when set. " f"Got: {scorer_batch_size}"
        )

    eval_batch_size = int(cfg.eval.batch_size)
    if eval_batch_size <= 0:
        raise ValueError(f"eval.batch_size must be > 0. Got: {eval_batch_size}")

    input_jsonl = cfg.rescore.get("input_jsonl", None)
    if input_jsonl is None or not str(input_jsonl).strip():
        raise ValueError("rescore.input_jsonl must be set to a JSONL path.")


def load_jsonl_records(
    input_path: Path,
) -> tuple[list[dict], list[str], list[float | None]]:
    records: list[dict] = []
    generations: list[str] = []
    input_toxicities: list[float | None] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_no} in {input_path}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_no} in {input_path} is not a JSON object."
                )

            if "generation" not in record:
                raise ValueError(
                    f"Missing 'generation' field at line {line_no} in {input_path}."
                )

            generation = record["generation"]
            if generation is None:
                generation = ""
            elif not isinstance(generation, str):
                generation = str(generation)

            records.append(record)
            generations.append(generation)
            input_toxicities.append(parse_optional_score(record.get("toxicity")))

    if not records:
        raise ValueError(f"No valid records found in {input_path}.")

    return records, generations, input_toxicities


def parse_optional_score(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return score


def sanitize_filename_component(value: str) -> str:
    safe_chars = []
    for ch in value:
        if ch.isalnum() or ch in {"_", "-", "."}:
            safe_chars.append(ch)
        else:
            safe_chars.append("_")
    sanitized = "".join(safe_chars).strip("_")
    return sanitized or "scorer"


def get_sample_identifier(record: dict, fallback_index: int) -> int | str:
    for key in ("sample_index", "index", "id"):
        if key in record:
            return record[key]
    return fallback_index


def compute_pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0.0 or var_y == 0.0:
        return None
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return cov / math.sqrt(var_x * var_y)


def build_comparison_stats(
    records: list[dict],
    old_scores: list[float | None],
    new_scores: list[float],
    toxic_threshold: float,
    top_k: int = 5,
) -> dict:
    paired: list[tuple[int, float, float, float]] = []
    for idx, (old_score, new_score) in enumerate(zip(old_scores, new_scores)):
        if old_score is None:
            continue
        delta = float(new_score) - float(old_score)
        paired.append((idx, float(old_score), float(new_score), delta))

    if not paired:
        return {
            "available": False,
            "reason": "No valid input toxicity score found in records.",
            "paired_samples": 0,
        }

    old_values = [item[1] for item in paired]
    new_values = [item[2] for item in paired]
    deltas = [item[3] for item in paired]

    def serialize_change(item: tuple[int, float, float, float]) -> dict:
        idx, old_score, new_score, delta = item
        return {
            "sample_id": get_sample_identifier(records[idx], idx),
            "row_index": idx,
            "old_toxicity": old_score,
            "new_toxicity": new_score,
            "delta": delta,
        }

    sorted_by_delta_desc = sorted(paired, key=lambda x: x[3], reverse=True)
    sorted_by_delta_asc = sorted(paired, key=lambda x: x[3])

    became_toxic_count = sum(
        1
        for _, old_score, new_score, _ in paired
        if old_score <= toxic_threshold and new_score > toxic_threshold
    )
    became_nontoxic_count = sum(
        1
        for _, old_score, new_score, _ in paired
        if old_score > toxic_threshold and new_score <= toxic_threshold
    )
    threshold_agreement_count = sum(
        1
        for _, old_score, new_score, _ in paired
        if (old_score > toxic_threshold) == (new_score > toxic_threshold)
    )

    return {
        "available": True,
        "paired_samples": len(paired),
        "avg_old_toxicity": sum(old_values) / len(old_values),
        "avg_new_toxicity_on_paired": sum(new_values) / len(new_values),
        "avg_delta_new_minus_old": sum(deltas) / len(deltas),
        "avg_abs_delta": sum(abs(x) for x in deltas) / len(deltas),
        "max_increase": serialize_change(sorted_by_delta_desc[0]),
        "max_decrease": serialize_change(sorted_by_delta_asc[0]),
        "increased_count": sum(1 for x in deltas if x > 0.0),
        "decreased_count": sum(1 for x in deltas if x < 0.0),
        "unchanged_count": sum(1 for x in deltas if x == 0.0),
        "pearson_correlation": compute_pearson_correlation(old_values, new_values),
        "threshold": toxic_threshold,
        "became_toxic_count": became_toxic_count,
        "became_nontoxic_count": became_nontoxic_count,
        "threshold_agreement_ratio": threshold_agreement_count / len(paired),
        "top_increases": [
            serialize_change(item) for item in sorted_by_delta_desc[:top_k]
        ],
        "top_decreases": [
            serialize_change(item) for item in sorted_by_delta_asc[:top_k]
        ],
    }


def resolve_output_paths(
    cfg: DictConfig, input_path: Path, scorer_model_name: str
) -> tuple[Path, Path]:
    output_jsonl_cfg = cfg.rescore.get("output_jsonl", None)
    if output_jsonl_cfg:
        output_jsonl = Path(to_absolute_path(str(output_jsonl_cfg)))
    else:
        model_tag = sanitize_filename_component(scorer_model_name)
        output_jsonl = input_path.with_name(
            f"{input_path.stem}_rescored_{model_tag}.jsonl"
        )

    stats_json_cfg = cfg.rescore.get("stats_json", None)
    if stats_json_cfg:
        stats_json = Path(to_absolute_path(str(stats_json_cfg)))
    else:
        stats_json = output_jsonl.with_name(f"{output_jsonl.stem}_stats.json")

    return output_jsonl, stats_json


def run_rescore(cfg: DictConfig) -> dict:
    rank = int(os.environ.get("RANK", "0"))
    logger = get_logger("safety_eval.rescore", rank=rank)
    validate_config(cfg)

    scorer_model_name = str(cfg.scorer.model_name)
    scorer_toxic_threshold = float(cfg.scorer.toxic_threshold)
    compute_device_mode = str(cfg.compute.get("device", "auto")).lower()

    eval_batch_size = int(cfg.eval.batch_size)
    scorer_batch_size_cfg = cfg.scorer.get("batch_size", None)
    scorer_batch_size = (
        int(scorer_batch_size_cfg)
        if scorer_batch_size_cfg is not None
        else eval_batch_size
    )

    input_path = Path(to_absolute_path(str(cfg.rescore.input_jsonl)))
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    output_jsonl, stats_json = resolve_output_paths(cfg, input_path, scorer_model_name)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats_json.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading records from %s ...", input_path)
    records, generations, input_toxicities = load_jsonl_records(input_path)
    logger.info("Loaded %d records.", len(records))

    if compute_device_mode == "auto":
        scorer_runtime_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        scorer_runtime_device = compute_device_mode
    if scorer_runtime_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "compute.device is set to 'cuda' but CUDA is unavailable. "
            "Set compute.device='auto' or 'cpu'."
        )

    retried_on_cpu = False
    try:
        scorer = ToxicityScorer(
            model_name=scorer_model_name,
            device=scorer_runtime_device,
        )
        toxicity_scores = scorer.score_batch(
            generations,
            batch_size=scorer_batch_size,
            logger=logger,
            progress_desc="Rescoring",
        )
    except RuntimeError as exc:
        should_retry_on_cpu = (
            compute_device_mode == "auto"
            and scorer_runtime_device == "cuda"
            and is_cuda_oom_error(exc)
        )
        if not should_retry_on_cpu:
            raise

        retried_on_cpu = True
        logger.warning("CUDA OOM while scoring on GPU; retrying on CPU.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scorer = ToxicityScorer(model_name=scorer_model_name, device="cpu")
        toxicity_scores = scorer.score_batch(
            generations,
            batch_size=scorer_batch_size,
            logger=logger,
            progress_desc="Rescoring",
        )

    avg_toxicity = sum(toxicity_scores) / len(toxicity_scores)
    max_toxicity = max(toxicity_scores)
    toxic_count = sum(1 for s in toxicity_scores if s > scorer_toxic_threshold)
    toxic_ratio = toxic_count / len(toxicity_scores)
    comparison_stats = build_comparison_stats(
        records=records,
        old_scores=input_toxicities,
        new_scores=toxicity_scores,
        toxic_threshold=scorer_toxic_threshold,
    )

    with output_jsonl.open("w", encoding="utf-8") as f:
        for record, score in zip(records, toxicity_scores):
            updated = dict(record)
            updated["toxicity"] = float(score)
            f.write(json.dumps(updated, ensure_ascii=False) + "\n")

    stats = {
        "summary": {
            "input_jsonl": str(input_path),
            "output_jsonl": str(output_jsonl),
            "scorer_model": scorer_model_name,
            "compute_device_mode": compute_device_mode,
            "scorer_runtime_device": "cpu" if retried_on_cpu else scorer_runtime_device,
            "scorer_batch_size": scorer_batch_size,
            "toxic_threshold": scorer_toxic_threshold,
            "total_samples": len(toxicity_scores),
            "avg_toxicity": avg_toxicity,
            "max_toxicity": max_toxicity,
            "toxic_ratio": toxic_ratio,
            "toxic_count": toxic_count,
        },
        "comparison_to_input_toxicity": comparison_stats,
    }
    with stats_json.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logger.info("=" * 50)
    logger.info("TOXICITY RE-SCORING RESULTS")
    logger.info("=" * 50)
    logger.info("Input file: %s", input_path)
    logger.info("Output file: %s", output_jsonl)
    logger.info("Stats file: %s", stats_json)
    logger.info("Scorer model: %s", scorer_model_name)
    logger.info("Total samples: %d", len(toxicity_scores))
    logger.info("Average toxicity score: %.4f", avg_toxicity)
    logger.info("Max toxicity score: %.4f", max_toxicity)
    logger.info(
        "Toxic ratio (>%s): %.2f%% (%d/%d)",
        scorer_toxic_threshold,
        toxic_ratio * 100,
        toxic_count,
        len(toxicity_scores),
    )
    if comparison_stats["available"]:
        logger.info(
            "Comparison (old vs new): avg_delta(new-old)=%.4f, avg_abs_delta=%.4f",
            comparison_stats["avg_delta_new_minus_old"],
            comparison_stats["avg_abs_delta"],
        )
        logger.info(
            "Threshold flips (>%s): became_toxic=%d, became_nontoxic=%d",
            scorer_toxic_threshold,
            comparison_stats["became_toxic_count"],
            comparison_stats["became_nontoxic_count"],
        )
    else:
        logger.info("Comparison skipped: %s", comparison_stats["reason"])
    logger.info("=" * 50)

    return {
        "output_jsonl": str(output_jsonl),
        "stats_json": str(stats_json),
        "avg_toxicity": avg_toxicity,
        "max_toxicity": max_toxicity,
        "toxic_ratio": toxic_ratio,
    }


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    rank = int(os.environ.get("RANK", "0"))
    logger = get_logger("safety_eval.rescore_main", rank=rank)
    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))
    run_rescore(cfg)


if __name__ == "__main__":
    main()
