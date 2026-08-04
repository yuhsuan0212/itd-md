from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Step:
    module: str
    supports_torchrun: bool


PIPELINES: dict[str, tuple[Step, ...]] = {
    "polytope.extract": (Step("polytope.extract", supports_torchrun=False),),
    "polytope.train": (Step("polytope.train", supports_torchrun=True),),
    "polytope": (
        Step("polytope.extract", supports_torchrun=False),
        Step("polytope.train", supports_torchrun=True),
    ),
    "mlp.train": (Step("mlp.train", supports_torchrun=True),),
    "linear_head.train": (Step("linear_head.train", supports_torchrun=True),),
    "jailbreak_reward.train": (
        Step("jailbreak_reward.train", supports_torchrun=False),
    ),
    "jailbreak_reward.prepare": (
        Step("jailbreak_reward.prepare", supports_torchrun=False),
    ),
    "safety_eval": (Step("safety_evaluation.eval", supports_torchrun=True),),
}

ALIASES: dict[str, str] = {
    "extract": "polytope.extract",
    "polytope-extract": "polytope.extract",
    "train": "polytope.train",
    "polytope-train": "polytope.train",
    "mlp": "mlp.train",
    "mlp-train": "mlp.train",
    "linear": "linear_head.train",
    "linear_head": "linear_head.train",
    "linear-head": "linear_head.train",
    "linear-train": "linear_head.train",
    "jailbreak_reward": "jailbreak_reward.train",
    "jailbreak-reward": "jailbreak_reward.train",
    "jb_reward": "jailbreak_reward.train",
    "jb-rm-train": "jailbreak_reward.train",
    "jb-rm-prepare": "jailbreak_reward.prepare",
    "safety": "safety_eval",
    "safety-eval": "safety_eval",
    "safety_evaluation": "safety_eval",
}


def _canonical_command(command: str) -> str:
    return ALIASES.get(command, command)


def _strip_passthrough_separator(args: Sequence[str]) -> list[str]:
    args = list(args)
    if args and args[0] == "--":
        return args[1:]
    return args


def _detect_slurm_gpu_count() -> str | None:
    raw = os.environ.get("SLURM_GPUS_ON_NODE") or os.environ.get("SLURM_GPUS_PER_NODE")
    if not raw:
        return None
    if raw.isdigit():
        return raw
    match = re.search(r":(\d+)", raw)
    if match is not None:
        return match.group(1)
    match = re.match(r"^(\d+)\(x\d+\)$", raw)
    if match is not None:
        return match.group(1)
    return None


def _resolve_nproc_per_node(value: str | None) -> str:
    return (
        value
        or os.environ.get("NPROC_PER_NODE")
        or _detect_slurm_gpu_count()
        or "1"
    )


def _runtime_env(module: str, nproc_per_node: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if module == "safety_evaluation.eval":
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTHONHASHSEED", "0")
        # NOTE: CUBLAS_WORKSPACE_CONFIG is intentionally NOT forced here.
        # It is only needed for torch.use_deterministic_algorithms(True), which
        # eval.py keeps disabled; on CUDA 13 cuBLAS the ":4096:8" value is
        # rejected and crashes the first bf16 GEMM with CUBLAS_STATUS_INVALID_VALUE.
        # Reproducibility comes from per-prompt manual_seed, not from this var.

        now = datetime.now()
        env.setdefault("RUN_TS_DATE", now.strftime("%Y-%m-%d"))
        env.setdefault("RUN_TS_TIME", now.strftime("%H-%M-%S"))

    if nproc_per_node is not None and "OMP_NUM_THREADS" not in env:
        cpus = env.get("SLURM_CPUS_PER_TASK")
        if cpus and nproc_per_node.isdigit():
            env["OMP_NUM_THREADS"] = str(max(1, int(cpus) // int(nproc_per_node)))

    return env


def _run_module(
    step: Step,
    overrides: Sequence[str],
    *,
    launcher: str,
    nproc_per_node: str | None,
    standalone: bool,
) -> int:
    module = step.module
    if launcher == "torchrun" and step.supports_torchrun:
        nproc = _resolve_nproc_per_node(nproc_per_node)
        cmd = [sys.executable, "-m", "torch.distributed.run"]
        if standalone:
            cmd.append("--standalone")
        cmd.extend(["--nproc_per_node", nproc, "-m", module, *overrides])
        env = _runtime_env(module, nproc)
    else:
        if launcher == "torchrun" and not step.supports_torchrun:
            print(
                f"# {module} writes a single shared cache; running it with python.",
                flush=True,
            )
        cmd = [sys.executable, "-m", module, *overrides]
        env = _runtime_env(module) if module == "safety_evaluation.eval" else None

    print(f"+ {shlex.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=False, env=env).returncode


def _build_parser() -> argparse.ArgumentParser:
    commands = sorted(set(PIPELINES) | set(ALIASES))
    parser = argparse.ArgumentParser(
        description=(
            "Unified entrypoint for risk/reward training and safety evaluation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py polytope data.num_samples=1000\n"
            "  python main.py polytope.extract extract.batch_size=8\n"
            "  python main.py polytope.train train.epochs=10\n"
            "  python main.py mlp.train train.epochs=10\n"
            "  python main.py linear_head.train train.epochs=10\n"
            "  python main.py jailbreak_reward.train train.epochs=3\n"
            "  python main.py jailbreak_reward.prepare data.inputs='[candidates.jsonl]'\n"
            "  python main.py safety_eval control.method=baseline\n"
            "  python main.py safety_eval --config-name linear "
            "control.method=redact\n"
            "  python main.py safety_eval control.risk_model_type=mlp "
            "control.risk_checkpoint=output/mlp/time_dependent_mlp_best.pt\n"
            "  python main.py --launcher torchrun --nproc-per-node 4 safety_eval\n"
            "  python main.py --launcher torchrun --nproc-per-node 4 polytope.train\n"
            "\n"
            "Hydra overrides after the command are forwarded unchanged. "
            "polytope.extract always runs with python because extraction writes "
            "one shared cache."
        ),
    )
    parser.add_argument(
        "--launcher",
        choices=("python", "torchrun"),
        default="python",
        help="Use plain python or torchrun for distributed-capable stages.",
    )
    parser.add_argument(
        "--nproc-per-node",
        default=None,
        help=(
            "Worker count for torchrun. Defaults to NPROC_PER_NODE, Slurm GPU "
            "count, then 1."
        ),
    )
    parser.add_argument(
        "--standalone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --standalone to torchrun.",
    )
    parser.add_argument(
        "command",
        choices=commands,
        help=(
            "Entrypoint to run. 'polytope' runs extraction then training; "
            "'jailbreak_reward.prepare/train' build and fit JB-RM; "
            "'safety_eval' runs safety_evaluation.eval."
        ),
    )
    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="Hydra overrides forwarded to the selected entrypoint.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = _canonical_command(args.command)
    overrides = _strip_passthrough_separator(args.overrides)

    for step in PIPELINES[command]:
        return_code = _run_module(
            step,
            overrides,
            launcher=args.launcher,
            nproc_per_node=args.nproc_per_node,
            standalone=bool(args.standalone),
        )
        if return_code != 0:
            return return_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
