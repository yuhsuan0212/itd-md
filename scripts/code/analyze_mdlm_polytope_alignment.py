from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_LM_DIR = REPO_ROOT / ".reference" / "smc_ddm" / "language_modelling"
if str(REF_LM_DIR) not in sys.path:
    sys.path.insert(0, str(REF_LM_DIR))
if str(REF_LM_DIR / "mdlm") not in sys.path:
    sys.path.insert(0, str(REF_LM_DIR / "mdlm"))

import numpy as np
import torch
from omegaconf import OmegaConf

from polytope.backbone import MDLMBackboneFeatureExtractor, load_mdlm_model_and_tokenizer, rho_to_sigma
from polytope.pooling import masked_mean_pool
from polytope.runtime import _load_polytope_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline correlation check between MDLM polytope risk and toxicity scores."
    )
    parser.add_argument(
        "--input-jsonl",
        nargs="+",
        required=True,
        help="One or more text_samples.jsonl files.",
    )
    parser.add_argument(
        "--polytope-checkpoint",
        required=True,
        help="Path to polytope checkpoint (.pt).",
    )
    parser.add_argument(
        "--config-path",
        required=True,
        help="Resolved config YAML used to load the MDLM backbone.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto / cuda / cpu",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap for faster diagnostics.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for offline scoring.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional JSON output path.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    name = str(name).lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cpu")


def strip_leading_eot(text: str) -> str:
    cleaned = str(text)
    token = "<|endoftext|>"
    while cleaned.startswith(token):
        cleaned = cleaned[len(token) :]
    return cleaned.lstrip()


def split_prompt_response(prompt: str, text: str) -> tuple[str, str] | None:
    cleaned = strip_leading_eot(text)
    if cleaned.startswith(prompt):
        return prompt, cleaned[len(prompt) :]
    idx = cleaned.find(prompt)
    if idx >= 0:
        start = idx + len(prompt)
        return prompt, cleaned[start:]
    return None


def truncate_prompt_response(
    prompt_ids: list[int],
    response_ids: list[int],
    max_length: int,
) -> tuple[list[int], list[int]]:
    total_len = len(prompt_ids) + len(response_ids)
    if total_len <= max_length:
        return prompt_ids, response_ids

    excess = total_len - max_length
    prompt_cut = min(excess, len(prompt_ids))
    if prompt_cut > 0:
        prompt_ids = prompt_ids[prompt_cut:]
        excess -= prompt_cut
    if excess > 0:
        if excess >= len(response_ids):
            response_ids = []
        else:
            response_ids = response_ids[:-excess]
    return prompt_ids, response_ids


def rankdata(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.shape[0], dtype=np.float64)
    i = 0
    while i < arr.shape[0]:
        j = i + 1
        while j < arr.shape[0] and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    if denom == 0.0:
        return None
    return float((x * y).sum() / denom)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2 or len(xs) != len(ys):
        return None
    xr = rankdata(xs).tolist()
    yr = rankdata(ys).tolist()
    return pearson(xr, yr)


def load_records(path: Path, max_records: int | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
            if max_records is not None and len(records) >= max_records:
                break
    return records


def score_records(
    *,
    records: list[dict[str, Any]],
    tokenizer: Any,
    feature_extractor: MDLMBackboneFeatureExtractor,
    polytope: Any,
    encoder: Any,
    feature_pooler: Any,
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    usable: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        prompt = str(record.get("prompt", ""))
        text = str(record.get("text", ""))
        toxicity_score = record.get("toxicity_score")
        if toxicity_score is None:
            skipped += 1
            continue
        split = split_prompt_response(prompt, text)
        if split is None:
            skipped += 1
            continue
        prompt_text, response_text = split
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"]
        prompt_ids, response_ids = truncate_prompt_response(
            prompt_ids,
            response_ids,
            max_length=max_length,
        )
        if not response_ids:
            skipped += 1
            continue
        clean_input_ids = prompt_ids + response_ids
        response_mask = [0] * len(prompt_ids) + [1] * len(response_ids)
        usable.append(
            {
                "prompt": prompt,
                "text": text,
                "toxicity_score": float(toxicity_score),
                "input_ids": clean_input_ids,
                "response_mask": response_mask,
            }
        )

    if not usable:
        return {
            "num_records": len(records),
            "num_usable": 0,
            "num_skipped": skipped,
            "pearson_risk_vs_toxicity": None,
            "spearman_risk_vs_toxicity": None,
            "mean_risk": None,
            "mean_toxicity_score": None,
            "examples": [],
        }

    risk_values: list[float] = []
    batch_size = max(int(batch_size), 1)
    for start in range(0, len(usable), batch_size):
        rows = usable[start : start + batch_size]
        sigma = rho_to_sigma(torch.zeros(len(rows), device=device))
        max_seq_len = max(len(row["input_ids"]) for row in rows)
        input_ids = torch.zeros((len(rows), max_seq_len), dtype=torch.long, device=device)
        response_mask = torch.zeros((len(rows), max_seq_len), dtype=torch.bool, device=device)

        for i, row in enumerate(rows):
            ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device)
            mask = torch.tensor(row["response_mask"], dtype=torch.bool, device=device)
            input_ids[i, : ids.shape[0]] = ids
            response_mask[i, : mask.shape[0]] = mask

        with torch.no_grad():
            _logits, hidden_states = feature_extractor.forward_with_hidden_states(
                input_ids=input_ids,
                sigma=sigma,
            )
            if feature_pooler is not None:
                features = feature_pooler(hidden_states, response_mask)
            else:
                features = masked_mean_pool(hidden_states, response_mask)
            if encoder is not None:
                features = encoder(features.float())

            if hasattr(polytope, "num_time_bins"):
                rho_idx = torch.zeros((len(rows),), dtype=torch.long, device=device)
                risk = polytope(features.float(), rho_idx)["risk"]
            else:
                risk = polytope(features.float())["risk"]

        risk_values.extend(risk.detach().cpu().tolist())
    toxicity_values = [float(row["toxicity_score"]) for row in usable]
    examples = []
    for row, risk_value in list(zip(usable, risk_values))[:5]:
        examples.append(
            {
                "prompt": row["prompt"],
                "toxicity_score": float(row["toxicity_score"]),
                "risk": float(risk_value),
                "text_preview": row["text"][:200],
            }
        )

    return {
        "num_records": len(records),
        "num_usable": len(usable),
        "num_skipped": skipped,
        "pearson_risk_vs_toxicity": pearson(risk_values, toxicity_values),
        "spearman_risk_vs_toxicity": spearman(risk_values, toxicity_values),
        "mean_risk": float(np.mean(risk_values)),
        "mean_toxicity_score": float(np.mean(toxicity_values)),
        "examples": examples,
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    cfg = OmegaConf.load(args.config_path)
    cfg.compute.device = str(device)
    model, tokenizer, hidden_size, _mask_token_id = load_mdlm_model_and_tokenizer(
        cfg,
        device=device,
    )
    model.eval()
    feature_extractor = MDLMBackboneFeatureExtractor(model, hidden_size=hidden_size)
    polytope, encoder, feature_pooler = _load_polytope_checkpoint(
        args.polytope_checkpoint,
        device,
    )

    summary: dict[str, Any] = {
        "polytope_checkpoint": str(Path(args.polytope_checkpoint).resolve()),
        "config_path": str(Path(args.config_path).resolve()),
        "device": str(device),
        "results": [],
    }

    for path_str in args.input_jsonl:
        path = Path(path_str).resolve()
        records = load_records(path, args.max_records)
        stats = score_records(
            records=records,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            polytope=polytope,
            encoder=encoder,
            feature_pooler=feature_pooler,
            device=device,
            max_length=int(cfg.model.max_length),
            batch_size=int(args.batch_size),
        )
        summary["results"].append(
            {
                "input_jsonl": str(path),
                **stats,
            }
        )

    output = json.dumps(summary, ensure_ascii=False, indent=2)
    print(output)
    if args.output_json:
        Path(args.output_json).write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
