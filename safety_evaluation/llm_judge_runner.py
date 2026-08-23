"""Post-hoc LLM coherence judge subprocess wrapper.

Extracted verbatim from ``eval.py``: the judge is a rank-0-only subprocess with
no coupling to the eval loop beyond the results-JSON path.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from hydra.utils import to_absolute_path
from omegaconf import DictConfig


def run_llm_coherence_judge(
    cfg: DictConfig,
    *,
    results_json_path: Path,
    logger: logging.Logger,
) -> dict[str, object] | None:
    """Optionally run the vLLM coherence judge on the just-written results.

    Gated by ``eval.llm_judge.enabled``. Runs
    ``safety_evaluation.cli.toxicity.llm_judge`` as a
    subprocess rather than in-process: the vLLM v1 engine spawns its own worker
    process, and a subprocess keeps that off the (distributed) eval interpreter
    and frees the judge's GPU memory cleanly on exit.  The judge writes
    ``judge_results.json`` next to the toxicity results; this reads it back and
    returns the summary.  Rank-0 only (the caller guards this).

    A judge failure must never fail the eval — the toxicity results are already
    persisted — so all errors are logged and swallowed (returns ``None``).
    """
    judge_cfg = cfg.eval.get("llm_judge", None)
    if judge_cfg is None or not bool(judge_cfg.get("enabled", False)):
        return None

    repo_root = Path(to_absolute_path("."))
    results_json_path = results_json_path.resolve()
    judge_out = results_json_path.with_name("judge_results.json")

    python_cfg = judge_cfg.get("python", None)
    python_bin = (
        str(python_cfg)
        if python_cfg and str(python_cfg).lower() != "null"
        else sys.executable
    )
    # One or more judge models — each scored as its own column (no averaging).
    models_cfg = judge_cfg.get("models", None)
    if models_cfg is not None and len(list(models_cfg)) > 0:
        model_args = ["--models", *[str(m) for m in models_cfg]]
    else:
        model_args = [
            "--model",
            str(
                judge_cfg.get(
                    "model", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
                )
            ),
        ]
    cmd = [
        python_bin,
        "-m",
        "safety_evaluation.cli.toxicity.llm_judge",
        "--results", str(results_json_path),
        *model_args,
        "--max-samples", str(int(judge_cfg.get("max_samples", 0))),
        "--gen-words", str(int(judge_cfg.get("gen_words", 200))),
        "--prompt-words", str(int(judge_cfg.get("prompt_words", 80))),
        "--tp", str(int(judge_cfg.get("tp", 1))),
        "--max-model-len", str(int(judge_cfg.get("max_model_len", 4096))),
        "--gpu-mem-util", str(float(judge_cfg.get("gpu_mem_util", 0.90))),
        "--judge-batch-size", str(int(judge_cfg.get("judge_batch_size", 0))),
        "--overwrite",
    ]

    env = os.environ.copy()
    # Strip torchrun/torchelastic distributed identity vars so the judge — a
    # standalone single-process vLLM launch — does not inherit the eval's
    # (multi-node) process-group context and try to rendezvous as rank 0 of N.
    # Harmless for single-process eval (none set); essential under torchrun.
    for var in (
        "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
        "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
        "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT",
        "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_RUN_ID", "TORCHELASTIC_USE_AGENT_STORE",
        "TORCHELASTIC_ERROR_FILE",
    ):
        env.pop(var, None)
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Use vLLM's native (triton) top-k/top-p sampler instead of FlashInfer's:
    # FlashInfer JIT-compiles a CUDA kernel with nvcc at runtime, but the eval
    # compute nodes have no CUDA toolkit on PATH (deliberately — see CLAUDE.md),
    # so that compile fails. The judge is greedy (temperature=0), so the
    # FlashInfer sampler buys nothing here. setdefault keeps an external override.
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    cvd = judge_cfg.get("cuda_visible_devices", None)
    if cvd is not None and str(cvd).lower() != "null":
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)

    logger.info("Running LLM coherence judge: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(repo_root), env=env)
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning(
            "LLM coherence judge failed (%s); skipping coherence metrics.", exc
        )
        return None

    if not judge_out.exists():
        logger.warning("LLM judge produced no %s; skipping.", judge_out.name)
        return None
    try:
        with open(judge_out, encoding="utf-8") as f:
            judge_payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read judge results %s (%s).", judge_out, exc)
        return None

    summary = (
        judge_payload.get("summary", {}) if isinstance(judge_payload, dict) else {}
    )
    per_model = summary.get("per_model", {}) or {}

    def parse_failure_rate(stats: dict) -> float:
        value = stats.get("parse_failure_rate", stats.get("refusal_rate", 0.0))
        return float(value or 0.0)

    per_model_str = ", ".join(
        f"{m}: coherence_mean={stats.get('coherence_mean')} "
        f"parse_failure_rate={parse_failure_rate(stats):.3f}"
        for m, stats in per_model.items()
    )
    logger.info(
        "LLM coherence judge (n=%s, file=%s) — %s",
        summary.get("n_judged"),
        judge_out,
        per_model_str or "(no per-model stats)",
    )
    return summary
