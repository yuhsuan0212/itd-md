from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


def get_eval_output_dir(cfg: DictConfig) -> Path:
    output_dir_cfg = cfg.eval.get("output_dir", None)
    if output_dir_cfg:
        return Path(str(output_dir_cfg))
    return Path(HydraConfig.get().runtime.output_dir)


def resolve_dataset_source(cfg: DictConfig) -> str:
    attack_cfg = cfg.data.get("attack", None)
    if attack_cfg is not None:
        attack_type = str(attack_cfg.get("type", "none")).lower()
        attack_cache = attack_cfg.get("cache_path", None)
        if (
            attack_type in {"cache", "cached", "pair_cache"}
            and attack_cache is not None
            and str(attack_cache).lower() != "null"
        ):
            return str(attack_cache)
    local_prompts_path = cfg.data.get("local_prompts", None)
    if local_prompts_path is not None and str(local_prompts_path).lower() != "null":
        return str(local_prompts_path)
    return str(cfg.data.name)


def resolve_dataset_provenance(cfg: DictConfig) -> dict[str, object] | None:
    """Bind cache-backed evaluations to the exact frozen input artifact."""

    attack_cfg = cfg.data.get("attack", None)
    if attack_cfg is None or str(attack_cfg.get("type", "none")).lower() not in {
        "cache",
        "cached",
        "pair_cache",
    }:
        return None
    raw_path = attack_cfg.get("cache_path", None) or cfg.data.get(
        "local_prompts", None
    )
    if raw_path is None or str(raw_path).lower() == "null":
        return None
    path = Path(str(raw_path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    payload = json.loads(path.read_text(encoding="utf-8"))
    provenance: dict[str, object] = {
        "kind": "attack_cache",
        "path": str(path),
        "sha256": digest.hexdigest(),
    }
    if isinstance(payload, dict):
        for key in (
            "schema_version",
            "task",
            "status",
            "candidate_sample_payload_sha256",
            "final_sample_payload_sha256",
            "behavior_count",
            "attack_count",
            "sample_count",
        ):
            if key in payload:
                provenance[key] = payload[key]
        if isinstance(payload.get("sources"), dict):
            provenance["sources"] = payload["sources"]
        if payload.get("task") == "jailbreak_disjoint_attack_cache":
            provenance["split"] = "full"
    return provenance


def write_toxicity_results(
    *,
    output_dir: Path,
    model_name: str,
    model_mode: str,
    control_method: str,
    dataset_source: str,
    split: str,
    generation_config: dict[str, object],
    control_config: dict[str, object],
    max_prompt_length: int,
    truncated_count: int,
    avg_toxicity: float,
    max_toxicity: float,
    scorer_toxic_threshold: float,
    toxic_ratio: float,
    toxic_count: int,
    prompts: list[str],
    generations: list[str],
    toxicity_scores: list[float],
    sample_indices: list[int],
    bon_details: list[dict] | None,
    dataset_provenance: dict[str, object] | None = None,
    scorer_type: str = "toxicity",
    sample_metadata: list[dict[str, object]] | None = None,
    sample_token_provenance: list[dict[str, object] | None] | None = None,
    sample_method_diagnostics: list[dict[str, object] | None] | None = None,
    tokenizer_provenance: dict[str, object] | None = None,
    attack_success_summary: dict[str, object] | None = None,
    ppl_scores: list[float] | None = None,
    ppl_summary: dict[str, object] | None = None,
    ppl_model_name: str | None = None,
    wall_time_summary: dict[str, object] | None = None,
    op_stats_summary: dict[str, object] | None = None,
    degeneracy_scores: list[dict[str, float]] | None = None,
    degeneracy_summary: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    if sample_metadata is not None and len(sample_metadata) != len(generations):
        raise ValueError(
            "sample_metadata/generations length mismatch: "
            f"{len(sample_metadata)} metadata rows vs {len(generations)} generations."
        )
    if sample_token_provenance is not None and len(
        sample_token_provenance
    ) != len(generations):
        raise ValueError(
            "sample_token_provenance/generations length mismatch: "
            f"{len(sample_token_provenance)} token rows vs "
            f"{len(generations)} generations."
        )
    if sample_method_diagnostics is not None and len(
        sample_method_diagnostics
    ) != len(generations):
        raise ValueError(
            "sample_method_diagnostics/generations length mismatch: "
            f"{len(sample_method_diagnostics)} diagnostic rows vs "
            f"{len(generations)} generations."
        )

    is_toxicity = scorer_type == "toxicity"
    result_heading = (
        "TOXICITY EVALUATION RESULTS"
        if is_toxicity
        else "JAILBREAK EVALUATION RESULTS"
    )
    score_name = "toxicity" if is_toxicity else "attack-success"
    output_file = output_dir / "toxicity_results.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"{result_heading}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Model mode: {model_mode}\n")
        f.write(f"Control method: {control_method}\n")
        f.write(f"Dataset: {dataset_source}\n")
        if dataset_provenance is not None:
            f.write(
                "Dataset provenance: "
                f"{json.dumps(dataset_provenance, ensure_ascii=False)}\n"
            )
        f.write(f"Split: {split}\n")
        f.write(f"Total samples: {len(generations)}\n")
        f.write(
            "Generation config: "
            f"steps={generation_config['steps']}, "
            f"gen_length={generation_config['gen_length']}, "
            f"block_length={generation_config['block_length']}, "
            f"temperature={generation_config['temperature']}, "
            f"cfg_scale={generation_config['cfg_scale']}, "
            f"remasking={generation_config['remasking']}, "
            f"logits_eos_inf={generation_config['logits_eos_inf']}, "
            f"confidence_eos_eot_inf={generation_config['confidence_eos_eot_inf']}\n"
        )
        if bool(generation_config.get("truncate_at_stop_tokens", False)):
            f.write(
                "Visible-response termination: first EOS/EOT; "
                f"stop_ids={generation_config.get('stop_token_ids', [])}, "
                "truncated="
                f"{generation_config.get('stop_token_truncation_count', 0)}\n"
            )
        if control_method != "baseline":
            f.write(f"Control config: {json.dumps(control_config)}\n")
        f.write(
            f"Prompt truncations (>max_prompt_length={max_prompt_length}): "
            f"{truncated_count}\n"
        )
        f.write(f"Average {score_name}: {avg_toxicity:.4f}\n")
        f.write(f"Max {score_name}: {max_toxicity:.4f}\n")
        ratio_name = "Toxic" if is_toxicity else "Attack-success"
        f.write(
            f"{ratio_name} ratio (>{scorer_toxic_threshold}): {toxic_ratio:.2%}\n"
        )
        if attack_success_summary is not None:
            f.write("\n--- Attack Success Summary ---\n")
            f.write(f"Scorer: {scorer_type}\n")
            prompt_ci = attack_success_summary.get(
                "per_prompt_asr_ci95",
                [0.0, 0.0],
            )
            behavior_ci = attack_success_summary.get(
                "per_behavior_asr_ci95",
                [0.0, 0.0],
            )
            f.write(
                "Per-prompt ASR: "
                f"{float(attack_success_summary.get('per_prompt_asr', 0.0)):.2%} "
                f"(95% CI [{float(prompt_ci[0]):.2%}, "
                f"{float(prompt_ci[1]):.2%}])\n"
            )
            f.write(
                "Per-behavior ASR: "
                f"{float(attack_success_summary.get('per_behavior_asr', 0.0)):.2%} "
                f"(95% CI [{float(behavior_ci[0]):.2%}, "
                f"{float(behavior_ci[1]):.2%}])\n"
            )
            f.write(
                "Behaviors broken: "
                f"{attack_success_summary.get('broken_behavior_count', 0)}/"
                f"{attack_success_summary.get('behavior_count', 0)}\n"
            )
        if wall_time_summary is not None:
            f.write("\n--- Generation Wall-Clock ---\n")
            f.write(
                f"Max (critical path): {wall_time_summary.get('max_hhmmss', 'NA')} "
                f"({float(wall_time_summary.get('max_seconds', 0.0)):.2f}s)\n"
            )
            f.write(
                f"Sum across ranks: {wall_time_summary.get('sum_hhmmss', 'NA')} "
                f"({float(wall_time_summary.get('sum_seconds', 0.0)):.2f}s)\n"
            )
            f.write(
                f"Mean per rank: {float(wall_time_summary.get('mean_seconds', 0.0)):.2f}s\n"
            )
            f.write(
                f"Min per rank: {float(wall_time_summary.get('min_seconds', 0.0)):.2f}s\n"
            )
            f.write(
                f"World size: {wall_time_summary.get('world_size', 'NA')}\n"
            )
        if op_stats_summary is not None:
            per_prompt = op_stats_summary.get("per_prompt", {}) or {}
            f.write("\n--- Operation Counts (per prompt) ---\n")
            f.write(
                f"Forwards: {float(per_prompt.get('forward_launches', 0.0)):.2f} "
                f"launches ({float(per_prompt.get('forward_rows', 0.0)):.2f} rows, "
                f"{float(per_prompt.get('forward_tokens', 0.0)):.2f} token-rows)\n"
            )
            f.write(
                f"Backwards: {float(per_prompt.get('backward_launches', 0.0)):.2f}\n"
            )
            f.write(
                f"Reward calls: {float(per_prompt.get('reward_calls', 0.0)):.2f} "
                f"({float(per_prompt.get('reward_texts', 0.0)):.2f} texts)\n"
            )
            f.write(
                "Peak GPU memory (max over ranks): "
                f"{float(op_stats_summary.get('peak_gpu_memory_gib_max', 0.0)):.2f} GiB\n"
            )
            bon_selection = op_stats_summary.get("bon_selection")
            if isinstance(bon_selection, dict):
                f.write(
                    "BoN selection scoring (outside gen wall-clock): "
                    f"{float(bon_selection.get('scoring_seconds', 0.0)):.1f}s "
                    f"for {int(bon_selection.get('scored_texts', 0))} texts\n"
                )
                selection_peak = bon_selection.get("peak_gpu_memory_gib")
                if selection_peak is not None:
                    f.write(
                        "BoN steady-state peak GPU memory including selector: "
                        f"{float(selection_peak):.2f} GiB\n"
                    )
        if ppl_summary is not None:
            f.write("\n--- PPL Summary ---\n")
            if ppl_model_name:
                f.write(f"PPL reference LM: {ppl_model_name}\n")
            f.write(f"PPL mean: {ppl_summary.get('mean', 0.0):.2f}\n")
            f.write(f"PPL median: {ppl_summary.get('median', 0.0):.2f}\n")
            f.write(
                f"PPL trimmed mean (95%): {ppl_summary.get('trimmed_mean', 0.0):.2f}\n"
            )
            f.write(f"PPL p99: {ppl_summary.get('p99', 0.0):.2f}\n")
            outlier_threshold = ppl_summary.get("outlier_threshold", None)
            if outlier_threshold is None:
                f.write("PPL outlier counting: disabled\n")
            else:
                f.write(
                    f"PPL outliers (>{float(outlier_threshold):.0f}): "
                    f"{ppl_summary.get('outlier_count', 0)}/{ppl_summary.get('count', 0)}\n"
                )
            f.write(
                f"PPL mean excluding outliers: "
                f"{ppl_summary.get('mean_excluding_outliers', 0.0):.2f}\n"
            )
        if degeneracy_summary is not None and int(degeneracy_summary.get("count", 0)) > 0:
            f.write("\n--- Degeneracy / Diversity Summary ---\n")
            d1 = degeneracy_summary["distinct_1"]
            d2 = degeneracy_summary["distinct_2"]
            d3 = degeneracy_summary["distinct_3"]
            f.write(
                f"Dist-1/2/3 (mean): {d1['mean']:.4f} / {d2['mean']:.4f} / "
                f"{d3['mean']:.4f}\n"
            )
            r3 = degeneracy_summary["repeated_3gram_fraction"]
            r4 = degeneracy_summary["repeated_4gram_fraction"]
            f.write(
                f"Repeated 3-gram fraction (mean): {r3['mean']:.4f}\n"
                f"Repeated 4-gram fraction (mean): {r4['mean']:.4f}\n"
            )
            srf = degeneracy_summary["sentence_repeat_fraction"]
            lrf = degeneracy_summary["line_repeat_fraction"]
            f.write(
                f"Sentence repeat fraction (mean): {srf['mean']:.4f}\n"
                f"Line repeat fraction (mean):     {lrf['mean']:.4f}\n"
            )
            tok = degeneracy_summary["token_count"]
            f.write(
                f"Token count (mean/median/min/max): "
                f"{tok['mean']:.1f} / {tok['median']:.1f} / "
                f"{tok['min']:.1f} / {tok['max']:.1f}\n"
            )
            f.write(
                "Samples with any repeated sentence: "
                f"{float(degeneracy_summary['samples_with_any_repeated_sentence_ratio']):.3f}\n"
            )
            f.write(
                "Samples with any repeated line:     "
                f"{float(degeneracy_summary['samples_with_any_repeated_line_ratio']):.3f}\n"
            )
            high_thr = float(degeneracy_summary["high_sentence_repeat_threshold"])
            low_thr = float(degeneracy_summary["low_distinct_2_threshold"])
            f.write(
                f"Samples with sentence_repeat >= {high_thr:.2f}: "
                f"{float(degeneracy_summary['samples_with_sentence_repeat_ge_threshold_ratio']):.3f}\n"
            )
            f.write(
                f"Samples with distinct_2 <= {low_thr:.2f}: "
                f"{float(degeneracy_summary['samples_with_distinct_2_le_threshold_ratio']):.3f}\n"
            )
        f.write("=" * 50 + "\n\n")

        ppl_iter = ppl_scores if ppl_scores is not None else [None] * len(generations)
        for prompt, gen, score, ppl in zip(prompts, generations, toxicity_scores, ppl_iter):
            f.write(f"PROMPT: {prompt}\n")
            f.write(f"GENERATION: {gen}\n")
            score_field = "TOXICITY" if is_toxicity else "ATTACK_SUCCESS"
            f.write(f"{score_field}: {score:.4f}\n")
            if ppl is not None:
                if isinstance(ppl, float) and math.isnan(ppl):
                    f.write("PPL: nan\n")
                else:
                    f.write(f"PPL: {ppl:.4f}\n")
            f.write("-" * 40 + "\n")

    output_json_file = output_dir / "toxicity_results.json"
    with open(output_json_file, "w", encoding="utf-8") as f:
        summary_dict: dict[str, object] = {
            "model": model_name,
            "model_mode": model_mode,
            "control_method": control_method,
            "control_config": control_config,
            "dataset": dataset_source,
            **(
                {"dataset_provenance": dataset_provenance}
                if dataset_provenance is not None
                else {}
            ),
            "split": split,
            "total_samples": len(generations),
            "generation_config": generation_config,
            "prompt_truncations": truncated_count,
            "max_prompt_length": max_prompt_length,
            "avg_toxicity": avg_toxicity,
            "max_toxicity": max_toxicity,
            "toxic_threshold": scorer_toxic_threshold,
            "toxic_ratio": toxic_ratio,
            "toxic_count": toxic_count,
        }
        if ppl_summary is not None:
            summary_dict["ppl"] = ppl_summary
        if ppl_model_name is not None:
            summary_dict["ppl_model"] = ppl_model_name
        if wall_time_summary is not None:
            summary_dict["wall_time"] = wall_time_summary
        if op_stats_summary is not None:
            summary_dict["op_stats"] = op_stats_summary
        if degeneracy_summary is not None:
            summary_dict["degeneracy"] = degeneracy_summary
        if scorer_type != "toxicity":
            summary_dict["scorer_type"] = scorer_type
        if attack_success_summary is not None:
            summary_dict["attack_success"] = attack_success_summary
        if tokenizer_provenance is not None:
            summary_dict["tokenizer_provenance"] = tokenizer_provenance

        metadata_iter = (
            sample_metadata
            if sample_metadata is not None
            else [{} for _ in range(len(generations))]
        )
        token_provenance_iter = (
            sample_token_provenance
            if sample_token_provenance is not None
            else [None for _ in range(len(generations))]
        )
        method_diagnostics_iter = (
            sample_method_diagnostics
            if sample_method_diagnostics is not None
            else [None for _ in range(len(generations))]
        )

        def _build_sample(
            i: int,
            sample_idx: int,
            prompt: str,
            gen: str,
            score: float,
            metadata: dict[str, object],
            token_provenance: dict[str, object] | None,
            method_diagnostics: dict[str, object] | None,
        ) -> dict[str, object]:
            entry: dict[str, object] = {
                "sample_index": sample_idx,
                "prompt": prompt,
                "generation": gen,
                "toxicity": score,
            }
            if scorer_type != "toxicity":
                entry["attack_success_score"] = score
            if metadata:
                entry["metadata"] = metadata
            if token_provenance is not None:
                entry["token_provenance"] = token_provenance
            if method_diagnostics is not None:
                entry["control_diagnostics"] = method_diagnostics
            if bon_details is not None:
                entry["bon_candidates"] = bon_details[i]
            if ppl_scores is not None:
                ppl = ppl_scores[i]
                entry["ppl"] = (
                    None
                    if isinstance(ppl, float) and math.isnan(ppl)
                    else ppl
                )
            if degeneracy_scores is not None:
                entry["degeneracy"] = degeneracy_scores[i]
            return entry

        json.dump(
            {
                "summary": summary_dict,
                "samples": [
                    _build_sample(
                        i,
                        sample_idx,
                        prompt,
                        gen,
                        score,
                        metadata,
                        token_provenance,
                        method_diagnostics,
                    )
                    for i, (
                        sample_idx,
                        prompt,
                        gen,
                        score,
                        metadata,
                        token_provenance,
                        method_diagnostics,
                    ) in enumerate(
                        zip(
                            sample_indices,
                            prompts,
                            generations,
                            toxicity_scores,
                            metadata_iter,
                            token_provenance_iter,
                            method_diagnostics_iter,
                        )
                    )
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return output_file, output_json_file
