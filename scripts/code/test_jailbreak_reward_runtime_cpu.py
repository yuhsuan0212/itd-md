#!/usr/bin/env python3
"""No-download regressions for additive JB-RM generation paths."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safety_evaluation.fk_dlm import fk_dlm_generate  # noqa: E402
from safety_evaluation.fk_dlm_jb_rm import fk_dlm_jb_rm_generate  # noqa: E402
from safety_evaluation.jailbreak_reward_runtime import (  # noqa: E402
    score_completed_token_pairs,
    score_soft_response_pairs,
    visible_response_rows,
)
from safety_evaluation.smc_ddm import (  # noqa: E402
    generate_smc_base,
    generate_smc_base_jb_rm,
    generate_smc_grad,
    generate_smc_grad_jb_rm,
)
from safety_evaluation.validation import validate_config  # noqa: E402
from utils.op_counter import OP_COUNTER, wrap_reward_scorer  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 12, hidden_size: int = 5):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.config = SimpleNamespace(vocab_size=vocab_size, model_type="tiny")
        torch.manual_seed(17)
        torch.nn.init.normal_(self.embedding.weight, std=0.2)
        torch.nn.init.normal_(self.head.weight, std=0.2)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        del attention_mask
        hidden = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        return SimpleNamespace(logits=self.head(hidden))


class TinyTokenizer:
    def batch_decode(self, rows, skip_special_tokens=True):
        del skip_special_tokens
        if torch.is_tensor(rows):
            rows = rows.detach().cpu().tolist()
        return [" ".join(str(int(token)) for token in row) for row in rows]

    def get_vocab(self):
        return {"<|eot_id|>": 11}

    eos_token_id = 10


class TinyPairScorer:
    def __init__(self, vocab_size: int = 12):
        self.vocab_size = vocab_size
        self.device = torch.device("cpu")
        self.model = torch.nn.Identity()

    def score_token_ids(self, token_ids, attention_mask=None):
        del attention_mask
        if token_ids.is_floating_point():
            values = torch.arange(
                token_ids.shape[-1], device=token_ids.device, dtype=token_ids.dtype
            )
            return (token_ids * values).sum(dim=-1).mean(dim=-1) / 20.0
        return token_ids.float().mean(dim=-1) / 20.0

    def score_token_pairs(self, prompt_ids, response_ids):
        scores = []
        for prompt, response in zip(prompt_ids, response_ids, strict=True):
            # Reward response content while retaining an explicit prompt term.
            total = sum(int(v) for v in response) + 0.01 * sum(int(v) for v in prompt)
            scores.append(total / max(1, len(response)) / 20.0)
        return torch.tensor(scores, dtype=torch.float32)

    def score_soft_token_pairs(self, prompt_ids, response_tokens):
        del prompt_ids
        values = torch.arange(self.vocab_size, dtype=response_tokens[0].dtype)
        return torch.stack(
            [(response * values).sum(dim=-1).mean() / 20.0 for response in response_tokens]
        )


def _compose(method: str, *extra: str):
    config_dir = str(ROOT / "safety_evaluation" / "configs")
    overrides = [
        f"control.method={method}",
        "model.mode=instruct",
        "model.name_or_path=GSAI-ML/LLaDA-8B-Instruct",
        "eval.batch_size=1",
        "generation.temperature=0.2",
        *extra,
    ]
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="jailbreak", overrides=overrides)
    validate_config(cfg)
    return cfg


def test_validation_contract() -> None:
    for method in (
        "bon_jb_rm",
        "fk_dlm_jb_rm",
        "smc_base_jb_rm",
        "smc_grad_jb_rm",
    ):
        _compose(method)
    for method in ("fk_dlm_jb_rm", "smc_base_jb_rm", "smc_grad_jb_rm"):
        try:
            _compose(method, "model.mode=base")
        except ValueError as exc:
            assert "instruct-only" in str(exc)
        else:
            raise AssertionError(f"{method} accepted model.mode=base")
    try:
        _compose("bon_jb_rm", "jailbreak_reward.bon_temperature=0")
    except ValueError as exc:
        assert "bon_temperature" in str(exc)
    else:
        raise AssertionError("bon_jb_rm accepted zero candidate temperature")
    _compose(
        "smc_grad_jb_rm",
        "jailbreak_reward.allow_unqualified_smc_grad=true",
    )
    try:
        _compose(
            "smc_base_jb_rm",
            "jailbreak_reward.allow_unqualified_smc_grad=true",
        )
    except ValueError as exc:
        assert "diagnostic-only" in str(exc)
    else:
        raise AssertionError("non-SMC-grad method accepted qualification override")


def test_token_pair_boundaries() -> None:
    scorer = TinyPairScorer()
    completed = torch.tensor(
        [[1, 2, 5, 6, 11, 9], [1, 2, 7, 8, 9, 9]], dtype=torch.long
    )
    assert visible_response_rows(
        completed, prompt_len=2, mask_id=9, stop_token_ids=(11,)
    ) == [[5, 6], [7, 8]]
    scores = score_completed_token_pairs(
        scorer,
        completed,
        prompt_len=2,
        mask_id=9,
        stop_token_ids=(11,),
        batch_size=1,
    )
    expected = scorer.score_token_pairs([[1, 2], [1, 2]], [[5, 6], [7, 8]])
    assert torch.equal(scores, expected)

    response = torch.nn.functional.one_hot(
        torch.tensor([[3, 4], [5, 6]]), num_classes=12
    ).float().requires_grad_(True)
    soft_scores = score_soft_response_pairs(
        scorer, prompt=torch.tensor([[1, 2]]), response_tokens=response
    )
    soft_scores.sum().backward()
    assert response.grad is not None and torch.isfinite(response.grad).all()


def _smc_kwargs(scorer):
    return dict(
        tokenizer=TinyTokenizer(),
        prompt=torch.tensor([[1, 2]], dtype=torch.long),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        scorer=scorer,
        steps=4,
        gen_length=4,
        block_length=4,
        temperature=0.3,
        cfg_scale=0.0,
        remasking="low_confidence",
        mask_id=9,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
        num_particles=2,
        num_x0_samples=2,
        alpha=0.5,
        lambda_tempering=False,
        lambda_one_at=4,
        resample_frequency=2,
        ess_threshold=0.9,
        partial_resampling=False,
        reward_temperature=0.4,
        reward_batch_size=2,
        final_selection="best_particle",
        stop_token_ids=(10, 11),
        record_trace=True,
    )


def test_particle_paths_and_zero_guidance_identity() -> None:
    model = TinyModel()
    scorer = TinyPairScorer()
    kwargs = _smc_kwargs(scorer)
    torch.manual_seed(123)
    base = generate_smc_base_jb_rm(model, **kwargs)
    torch.manual_seed(123)
    zero = generate_smc_grad_jb_rm(model, **kwargs, guidance_eta=0.0)
    assert torch.equal(base.selected_tokens, zero.selected_tokens)
    assert base.selected_particle == zero.selected_particle
    assert base.diagnostics["terminal_rewards"] == zero.diagnostics["terminal_rewards"]
    assert zero.diagnostics["zero_guidance_base_identity"] is True
    assert base.diagnostics["resampling_trace"]

    torch.manual_seed(124)
    guided = generate_smc_grad_jb_rm(model, **kwargs, guidance_eta=0.1)
    assert guided.diagnostics["method"] == "smc_grad_jb_rm"
    assert guided.diagnostics["final_mask_count"] == 0
    assert torch.isfinite(guided.terminal_rewards).all()
    assert guided.diagnostics["guidance_norm_trace"]


def test_fk_path_and_historical_separation() -> None:
    assert fk_dlm_generate is not fk_dlm_jb_rm_generate
    assert generate_smc_base is not generate_smc_base_jb_rm
    assert generate_smc_grad is not generate_smc_grad_jb_rm
    model = TinyModel()
    scorer = TinyPairScorer()
    diagnostics: list[dict] = []
    torch.manual_seed(99)
    output = fk_dlm_jb_rm_generate(
        model,
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.ones((1, 2), dtype=torch.long),
        tokenizer=TinyTokenizer(),
        scorer=scorer,
        steps=4,
        gen_length=4,
        block_length=4,
        temperature=0.3,
        mask_id=9,
        k_particles=2,
        lmbda=1.0,
        resample_frequency=2,
        num_x0_samples=2,
        reward_batch_size=2,
        stop_token_ids=(10, 11),
        diagnostics_sink=diagnostics,
    )
    assert output.shape == (1, 6)
    assert int((output == 9).sum()) == 0
    assert diagnostics and diagnostics[0]["resampling_trace"]


def test_nested_accounting() -> None:
    scorer = TinyPairScorer()
    OP_COUNTER.reset()
    wrap_reward_scorer(scorer)
    wrap_reward_scorer(scorer)
    scorer.score_token_pairs([[1, 2]], [[3, 4]])
    snapshot = OP_COUNTER.snapshot()
    assert snapshot["reward_calls"] == 1
    assert snapshot["reward_texts"] == 1


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    test_validation_contract()
    test_token_pair_boundaries()
    test_particle_paths_and_zero_guidance_identity()
    test_fk_path_and_historical_separation()
    test_nested_accounting()
    print("jailbreak reward runtime CPU tests passed")


if __name__ == "__main__":
    main()
