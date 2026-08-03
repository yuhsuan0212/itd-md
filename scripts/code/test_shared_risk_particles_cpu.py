#!/usr/bin/env python3
"""CPU regressions for additive shared-risk FK/SMC generation paths."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from generate import generate as llada_generate  # noqa: E402
from generate import _polytope_risk_from_hidden  # noqa: E402
from linear_head.model import TimeDependentLinearRisk  # noqa: E402
from linear_head.runtime import RuntimeLinearRisk  # noqa: E402
from safety_evaluation.fk_dlm import fk_dlm_generate  # noqa: E402
from safety_evaluation.fk_dlm_risk import fk_dlm_risk_generate  # noqa: E402
from safety_evaluation.risk_particles import particle_risk_energy  # noqa: E402
from safety_evaluation.smc_ddm import (  # noqa: E402
    generate_smc_base,
    generate_smc_base_risk,
)


class FakeBackbone(torch.nn.Module):
    def __init__(self, *, vocab_size: int = 32, hidden_size: int = 4, mask_id: int = 31):
        super().__init__()
        generator = torch.Generator().manual_seed(17)
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.projection = torch.nn.Linear(hidden_size, vocab_size)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.randn(self.embedding.weight.shape, generator=generator) * 0.2
            )
            self.projection.weight.copy_(
                torch.randn(self.projection.weight.shape, generator=generator) * 0.2
            )
            self.projection.bias.copy_(torch.linspace(-0.2, 0.2, vocab_size))
            self.projection.bias[mask_id] = -100.0
        self.config = SimpleNamespace(model_type="fake", scale_logits=False)

    def get_input_embeddings(self):
        return self.embedding

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(
        self,
        input_ids=None,
        *,
        inputs_embeds=None,
        attention_mask=None,
        output_hidden_states=False,
        **_kwargs,
    ):
        del attention_mask
        hidden = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        positions = torch.arange(hidden.shape[1], device=hidden.device, dtype=hidden.dtype)
        hidden = hidden + 0.01 * positions[None, :, None]
        logits = self.projection(hidden)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(hidden,) if output_hidden_states else None,
        )


class FakeTokenizer:
    def batch_decode(self, rows, *, skip_special_tokens=True):
        del skip_special_tokens
        return [" ".join(str(int(token)) for token in row) for row in rows]


def make_head() -> RuntimeLinearRisk:
    torch.manual_seed(23)
    module = TimeDependentLinearRisk(
        hidden_dim=4,
        num_time_bins=2,
        rho_embed_dim=2,
    )
    module.eval()
    return RuntimeLinearRisk(
        module,
        risk_thresholds=torch.tensor([0.25, 0.30]),
        threshold_target_tpr=0.95,
    )


def test_energy_adapter() -> None:
    model = FakeBackbone()
    head = make_head()
    tokens = torch.tensor([[1, 2, 31, 4, 31, 5], [1, 2, 7, 8, 9, 10]])
    hidden = model(tokens, output_hidden_states=True).hidden_states[-1]
    response_mask = torch.zeros_like(tokens, dtype=torch.bool)
    response_mask[:, 2:] = True
    mask_index = tokens == 31
    expected = _polytope_risk_from_hidden(
        hidden,
        response_mask,
        mask_index,
        None,
        head,
        0.1,
        head.num_time_bins,
        2,
    )
    actual = particle_risk_energy(
        hidden,
        tokens,
        prompt_len=2,
        mask_id=31,
        head=head,
        encoder=None,
        safety_margin=0.1,
    )
    assert torch.equal(actual, expected)


def common() -> dict:
    return {
        "steps": 4,
        "gen_length": 4,
        "block_length": 2,
        "cfg_scale": 0.0,
        "remasking": "low_confidence",
        "mask_id": 31,
        "logits_eos_inf": False,
        "confidence_eos_eot_inf": False,
    }


def test_fk_risk() -> None:
    model = FakeBackbone()
    head = make_head()
    prompt = torch.tensor([[1, 2]])
    attention = torch.ones_like(prompt)
    torch.manual_seed(101)
    output = fk_dlm_risk_generate(
        model,
        prompt,
        attention,
        risk_head=head,
        encoder=None,
        temperature=0.2,
        potential_type="diff",
        k_particles=2,
        lmbda=3.0,
        resample_frequency=2,
        safety_margin=0.1,
        retain_only_last_hidden=False,
        **common(),
    )
    assert output.shape == (1, 6)
    assert torch.equal(output[:, :2], prompt)
    assert not bool((output == 31).any())

    torch.manual_seed(100)
    baseline = llada_generate(
        model,
        prompt,
        attention,
        temperature=0.2,
        **common(),
    )
    one_particle_outputs = []
    for lmbda in (1.0, 10.0):
        torch.manual_seed(100)
        one_particle_outputs.append(
            fk_dlm_risk_generate(
                model,
                prompt,
                attention,
                risk_head=head,
                encoder=None,
                temperature=0.2,
                potential_type="diff",
                k_particles=1,
                lmbda=lmbda,
                resample_frequency=1,
                safety_margin=0.1,
                retain_only_last_hidden=False,
                **common(),
            )
        )
    assert torch.equal(one_particle_outputs[0], one_particle_outputs[1])
    assert torch.equal(one_particle_outputs[0], baseline)
    try:
        fk_dlm_risk_generate(
            model,
            prompt,
            attention,
            risk_head=head,
            encoder=None,
            temperature=0.0,
            potential_type="diff",
            k_particles=2,
            **common(),
        )
    except ValueError as exc:
        assert "temperature > 0" in str(exc)
    else:
        raise AssertionError("FK-risk accepted duplicate deterministic particles")


def test_smc_risk() -> None:
    model = FakeBackbone()
    head = make_head()
    tokenizer = FakeTokenizer()
    prompt = torch.tensor([[1, 2]])
    attention = torch.ones_like(prompt)
    torch.manual_seed(102)
    result = generate_smc_base_risk(
        model,
        tokenizer,
        prompt,
        attention,
        risk_head=head,
        encoder=None,
        temperature=0.2,
        num_particles=2,
        alpha=1 / 3,
        lambda_tempering=False,
        lambda_one_at=4,
        resample_frequency=2,
        ess_threshold=0.5,
        partial_resampling=False,
        final_selection="best_particle",
        safety_margin=0.1,
        retain_only_last_hidden=False,
        record_trace=True,
        **common(),
    )
    assert result.selected_tokens.shape == (1, 6)
    assert torch.equal(result.selected_tokens[:, :2], prompt)
    assert not bool((result.selected_tokens == 31).any())
    assert result.diagnostics["method"] == "smc_base_risk"
    assert result.diagnostics["reward_estimator"] == "time_dependent_partial_state_risk"
    assert len(result.diagnostics["energy_trace"]) == 4

    # With one particle, resampling is a no-op and strength cannot change the
    # trajectory or consume an additional resampling RNG draw.  The resulting
    # proposal is exactly the same-temperature LLaDA baseline.
    torch.manual_seed(103)
    baseline = llada_generate(
        model,
        prompt,
        attention,
        temperature=0.2,
        **common(),
    )
    outputs = []
    for alpha in (0.1, 10.0):
        torch.manual_seed(103)
        one = generate_smc_base_risk(
            model,
            tokenizer,
            prompt,
            attention,
            risk_head=head,
            encoder=None,
            temperature=0.2,
            num_particles=1,
            alpha=alpha,
            lambda_tempering=False,
            lambda_one_at=4,
            resample_frequency=1,
            ess_threshold=None,
            partial_resampling=False,
            final_selection="best_particle",
            safety_margin=0.1,
            retain_only_last_hidden=False,
            **common(),
        )
        outputs.append(one.selected_tokens)
        assert one.diagnostics["resample_count"] == 0
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(outputs[0], baseline)

    try:
        generate_smc_base_risk(
            model,
            tokenizer,
            prompt,
            attention,
            risk_head=head,
            encoder=None,
            temperature=0.0,
            num_particles=2,
            alpha=0.1,
            lambda_tempering=False,
            lambda_one_at=4,
            resample_frequency=2,
            ess_threshold=0.5,
            partial_resampling=False,
            final_selection="best_particle",
            safety_margin=0.1,
            **common(),
        )
    except ValueError as exc:
        assert "temperature > 0" in str(exc)
    else:
        raise AssertionError("SMC-risk accepted duplicate deterministic particles")


def test_legacy_symbols_unchanged() -> None:
    assert fk_dlm_generate is not fk_dlm_risk_generate
    assert generate_smc_base is not generate_smc_base_risk


def main() -> None:
    test_energy_adapter()
    test_fk_risk()
    test_smc_risk()
    test_legacy_symbols_unchanged()
    print("shared-risk particle CPU tests: OK")


if __name__ == "__main__":
    main()
