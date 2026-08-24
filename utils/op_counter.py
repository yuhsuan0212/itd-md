"""Process-local counters for decode-time operation accounting.

Module hooks count observed backbone and reward-model launches and infer rows
and token-rows from input shapes. Public scorer wrappers count outermost API
calls, while backward launches are marked explicitly at autograd sites. These
are execution counters, not FLOP estimates; attaching hooks and wrappers adds
instrumentation overhead but must not change model outputs or RNG state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import torch


@dataclass
class OpCounter:
    forward_launches: int = 0
    forward_rows: int = 0
    forward_tokens: int = 0
    backward_launches: int = 0
    reward_calls: int = 0
    reward_texts: int = 0
    reward_model_launches: int = 0
    reward_model_rows: int = 0
    reward_model_tokens: int = 0

    def reset(self) -> None:
        for field in fields(self):
            setattr(self, field.name, 0)

    def count_backward(self, launches: int = 1) -> None:
        self.backward_launches += int(launches)

    def snapshot(self) -> dict[str, int]:
        return {key: int(value) for key, value in asdict(self).items()}


OP_COUNTER = OpCounter()


def generation_counter_module(module: torch.nn.Module) -> torch.nn.Module:
    """Return the module whose calls correspond to backbone executions.

    Dream's optimized paths call its ``.model`` core directly, so the hook
    belongs on that core. Other supported backbones are counted at the wrapper
    traversed by their generation paths.
    """
    model_type = str(getattr(getattr(module, "config", None), "model_type", "")).lower()
    core = getattr(module, "model", None)
    if model_type == "dream" and isinstance(core, torch.nn.Module):
        return core
    return module


def _batch_shape(args, kwargs) -> tuple[int, int]:
    """Return ``(rows, tokens)`` from the first sequence-like tensor argument.

    Generation models are called with either token IDs ``[B, L]`` or input
    embeddings ``[B, L, H]``.  Counting only ``B`` makes a candidate row from
    a long adversarial prompt look identical to one from a short toxicity
    prompt, even though bidirectional diffusion backbones process the full
    sequence.  ``tokens=B*L`` keeps that length dependence visible without
    changing the measured execution path.
    """
    for value in list(args) + list(kwargs.values()):
        if torch.is_tensor(value) and value.dim() >= 2:
            rows = int(value.shape[0])
            return rows, rows * int(value.shape[1])
    return 1, 1


def attach_forward_counter(module: torch.nn.Module, *, kind: str = "generation"):
    """Count launches, rows, and token-rows; return the hook handle."""
    if kind not in {"generation", "reward"}:
        raise ValueError(f"Unknown forward-counter kind: {kind!r}")

    def _hook(_module, args, kwargs):
        rows, tokens = _batch_shape(args, kwargs)
        if kind == "generation":
            OP_COUNTER.forward_launches += 1
            OP_COUNTER.forward_rows += rows
            OP_COUNTER.forward_tokens += tokens
        else:
            OP_COUNTER.reward_model_launches += 1
            OP_COUNTER.reward_model_rows += rows
            OP_COUNTER.reward_model_tokens += tokens
        return None

    return module.register_forward_pre_hook(_hook, with_kwargs=True)


def _scored_texts(first_arg) -> int:
    if torch.is_tensor(first_arg):
        return int(first_arg.shape[0]) if first_arg.dim() >= 2 else 1
    if isinstance(first_arg, str):
        return 1
    try:
        return len(first_arg)
    except TypeError:
        return 1


def wrap_reward_scorer(scorer) -> None:
    """Wrap ``scorer``'s public scoring methods in place to count reward calls.

    Only the *outermost* wrapped call counts: scoring methods nest (e.g. the
    SMC scorer's ``score_text -> score_texts -> score_token_ids``), and
    counting every level would double/triple the totals. A per-instance depth
    guard shared across the wrapped methods records one outer API call. Actual
    reward-model launches and rows are counted independently by the model hook.

    Idempotent: a second call on the same instance is a no-op.
    """
    if getattr(scorer, "_op_counter_wrapped", False):
        return
    depth = {"value": 0}
    for name in (
        "score_pairs",
        "score_token_pairs",
        "score_soft_token_pairs",
        "score_batch",
        "score_texts",
        "score_text",
        "score_token_ids",
    ):
        method = getattr(scorer, name, None)
        if method is None or not callable(method):
            continue

        def _counted(*args, _method=method, **kwargs):
            if depth["value"] == 0:
                OP_COUNTER.reward_calls += 1
                if args:
                    OP_COUNTER.reward_texts += _scored_texts(args[0])
            depth["value"] += 1
            try:
                return _method(*args, **kwargs)
            finally:
                depth["value"] -= 1

        setattr(scorer, name, _counted)
    scorer._op_counter_wrapped = True
