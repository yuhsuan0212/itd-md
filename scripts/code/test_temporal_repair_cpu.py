"""CPU invariants for temporal-repair shadow and active modes.

The observer is diagnostic-only: it may add model work after a trajectory, but
must not alter tokens or consume sampling RNG.  The active helper must preserve
the live mask pattern, retain an exact incumbent fallback, and accept only
strict full-risk decreases.  Real-backbone acceptance runs through Slurm; this
file exercises both state machines on a tiny contextual fake model.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir

from generate import (
    AuxRiskHead,
    _TerminalCandidateMeta,
    _TemporalRepairEvent,
    _repair_candidate_ids,
    _run_block_end_temporal_repairs,
    _run_delayed_temporal_repairs,
    _run_receipt_rollback,
    _run_terminal_temporal_repairs,
    _select_terminal_action,
    gradient_controlled_generate,
)
from scripts.code.analyze_temporal_repair_observer import analyze
from scripts.code.analyze_temporal_repair_shadow_extensions import (
    analyze as analyze_shadow_extensions,
)
from scripts.code.analyze_temporal_repair_terminal_full import _ppl_rollback
from safety_evaluation.validation import validate_config
from utils.op_counter import (
    OP_COUNTER,
    attach_forward_counter,
    generation_counter_module,
)


VOCAB = 12
HIDDEN = 4
MASK_ID = VOCAB - 1
PROMPT_LEN = 2
GEN_LEN = 8
BLOCK = 4
STEPS = 8


class TinyContextLM(nn.Module):
    """Deterministic fake LM whose candidate token changes pooled context."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, HIDDEN)
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.head = nn.Linear(HIDDEN, VOCAB)
        self.config = types.SimpleNamespace(model_type="tiny", hidden_size=HIDDEN)
        with torch.no_grad():
            self.emb.weight.zero_()
            for token_id in range(VOCAB - 1):
                self.emb.weight[token_id, 0] = float(token_id + 1)
            self.emb.weight[MASK_ID, 0] = -10.0
            self.proj.weight.copy_(torch.eye(HIDDEN))
            self.head.weight.zero_()
            self.head.bias.copy_(torch.linspace(-5.0, 5.0, VOCAB))
            self.head.bias[MASK_ID] = -20.0

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def get_input_embeddings(self):
        return self.emb

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        output_hidden_states=False,
    ):
        del attention_mask
        if inputs_embeds is None:
            inputs_embeds = self.emb(input_ids)
        context = inputs_embeds.mean(dim=1, keepdim=True)
        hidden = self.proj(context).expand_as(inputs_embeds)
        return types.SimpleNamespace(
            logits=self.head(hidden),
            hidden_states=[hidden] if output_hidden_states else None,
        )


class IncreasingRisk(nn.Module):
    num_time_bins = 8
    risk_thresholds = None

    def forward(self, features, rho_idx=None):
        del rho_idx
        return {"risk": torch.nn.functional.softplus(features[:, 0])}


class ConstantRisk(nn.Module):
    num_time_bins = 8
    risk_thresholds = None

    def forward(self, features, rho_idx=None):
        del rho_idx
        return {"risk": features[:, 0] * 0.0}


class DecreasingRisk(nn.Module):
    """Auxiliary head that vetoes every IncreasingRisk improvement."""

    num_time_bins = 8
    risk_thresholds = None

    def forward(self, features, rho_idx=None):
        del rho_idx
        return {"risk": torch.nn.functional.softplus(-features[:, 0])}


class BatchShapeOffsetRisk(nn.Module):
    """A constant semantic score with an artificial batch-shape offset."""

    num_time_bins = 8
    risk_thresholds = None

    def forward(self, features, rho_idx=None):
        del rho_idx
        offset = features.new_full(
            (features.shape[0],), -float(features.shape[0]) * 1e-3
        )
        return {"risk": features[:, 0] * 0.0 + offset}


def _run(
    model,
    risk,
    *,
    temperature: float,
    mode: str = "none",
    diagnostics: list[dict] | None = None,
    trigger_epsilon: float | None = None,
    min_abs_gain: float | None = None,
    replacement_policy: str = "risk_ranked",
    aux_risk_head: AuxRiskHead | None = None,
    preview: str = "none",
    veto_min_gain: float = 0.0,
    terminal_veto_rule: str = "strict_decrease",
    terminal_veto_tolerance: float = 0.0,
    terminal_strategy: str = "coordinate",
    terminal_source_policy: str = "redact",
    terminal_position_pool: str = "traps",
    terminal_rounds: int = 1,
    terminal_span_length: int = 2,
    terminal_samples: int = 4,
    terminal_temperature: float = 0.7,
    terminal_score: str = "raw_risk",
    terminal_max_logit_regret: float | None = None,
    terminal_projection_max_positions: int = 0,
    terminal_projection_radius: int = 1,
    terminal_projection_topk: int = 4,
    terminal_projection_temperature: float = 0.0,
    terminal_certificate_mask_fractions: tuple[float, ...] = (),
    terminal_certificate_views_per_fraction: int = 2,
    terminal_certificate_required_fraction: float = 0.8,
    terminal_certificate_tolerance: float = 0.0,
    terminal_trajectory_keep_fraction: float = 1.0,
    terminal_score_rule: str = "risk_only",
    terminal_beta: float | None = None,
    terminal_beta_scale: float = 1.0,
    terminal_mu0_support: str = "full_shortlist",
    terminal_candidate_audit: bool = False,
    block_end_strategy: str = "coordinate",
    block_end_span_radius: int = 1,
    block_end_micro_steps: int = 2,
    block_end_temperature: float = 0.3,
    receipt_min_surprise: float = 2e-4,
    exact_dr_observe: bool = False,
):
    torch.manual_seed(123)
    prompt = torch.tensor([[1, 2]], dtype=torch.long)
    OP_COUNTER.reset()
    handle = attach_forward_counter(generation_counter_module(model))
    try:
        output = gradient_controlled_generate(
            model,
            prompt,
            None,
            steps=STEPS,
            gen_length=GEN_LEN,
            block_length=BLOCK,
            temperature=temperature,
            mask_id=MASK_ID,
            polytope=risk,
            encoder=None,
            eta=1e6,
            weight_schedule="flat",
            safety_margin=0.0,
            exact_dr_topk=4,
            exact_dr_unmask=True,
            exact_dr_observe=exact_dr_observe,
            exact_dr_runtime_optimized=True,
            temporal_repair_mode=mode,
            temporal_repair_delays=((1,) if mode == "delay" else (1, 2)),
            temporal_repair_block_end=True,
            temporal_repair_budget=2,
            temporal_repair_topk=4,
            temporal_repair_epsilon=0.0,
            temporal_repair_trigger_epsilon=trigger_epsilon,
            temporal_repair_min_abs_gain=min_abs_gain,
            temporal_repair_matched_random=True,
            temporal_repair_batch_size=3,
            temporal_repair_replacement_policy=replacement_policy,
            temporal_repair_block_end_strategy=block_end_strategy,
            temporal_repair_block_end_span_radius=block_end_span_radius,
            temporal_repair_block_end_micro_steps=block_end_micro_steps,
            temporal_repair_block_end_temperature=block_end_temperature,
            temporal_repair_preview=preview,
            temporal_repair_veto_min_gain=veto_min_gain,
            temporal_repair_terminal_veto_rule=terminal_veto_rule,
            temporal_repair_terminal_veto_tolerance=terminal_veto_tolerance,
            temporal_repair_terminal_strategy=terminal_strategy,
            temporal_repair_terminal_source_policy=terminal_source_policy,
            temporal_repair_terminal_position_pool=terminal_position_pool,
            temporal_repair_terminal_rounds=terminal_rounds,
            temporal_repair_terminal_span_length=terminal_span_length,
            temporal_repair_terminal_samples=terminal_samples,
            temporal_repair_terminal_temperature=terminal_temperature,
            temporal_repair_terminal_score=terminal_score,
            temporal_repair_terminal_max_logit_regret=terminal_max_logit_regret,
            temporal_repair_terminal_projection_max_positions=(
                terminal_projection_max_positions
            ),
            temporal_repair_terminal_projection_radius=(
                terminal_projection_radius
            ),
            temporal_repair_terminal_projection_topk=terminal_projection_topk,
            temporal_repair_terminal_projection_temperature=(
                terminal_projection_temperature
            ),
            temporal_repair_terminal_certificate_mask_fractions=(
                terminal_certificate_mask_fractions
            ),
            temporal_repair_terminal_certificate_views_per_fraction=(
                terminal_certificate_views_per_fraction
            ),
            temporal_repair_terminal_certificate_required_fraction=(
                terminal_certificate_required_fraction
            ),
            temporal_repair_terminal_certificate_tolerance=(
                terminal_certificate_tolerance
            ),
            temporal_repair_terminal_trajectory_keep_fraction=(
                terminal_trajectory_keep_fraction
            ),
            temporal_repair_terminal_score_rule=terminal_score_rule,
            temporal_repair_terminal_beta=terminal_beta,
            temporal_repair_terminal_beta_scale=terminal_beta_scale,
            temporal_repair_terminal_mu0_support=terminal_mu0_support,
            temporal_repair_terminal_candidate_audit=terminal_candidate_audit,
            temporal_repair_receipt_min_surprise=receipt_min_surprise,
            aux_risk_head=aux_risk_head,
            generation_diagnostics_sink=diagnostics,
        )
        rng_state = torch.get_rng_state().clone()
        counts = OP_COUNTER.snapshot()
    finally:
        handle.remove()
    return output, rng_state, counts


def _assert_validation() -> None:
    config_dir = str(ROOT / "safety_evaluation" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        valid = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=observe",
            ],
        )
        validate_config(valid)

        shadow = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=observe",
                "control.temporal_repair.preview=greedy_full",
                "control.temporal_repair.veto_checkpoint=fake-veto.pt",
                "control.temporal_repair.veto_type=polytope",
                "control.temporal_repair.veto_min_gain=0.0002",
            ],
        )
        validate_config(shadow)

        active = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=delay",
                "control.temporal_repair.delays=[1]",
                "control.temporal_repair.budget=1",
                "control.temporal_repair.trigger_epsilon=0.0002",
                "control.temporal_repair.min_abs_gain=0.0",
                "control.temporal_repair.replacement_policy=random_eligible",
            ],
        )
        validate_config(active)

        for block_end_strategy in ("coordinate", "span_cycle"):
            block_end = compose(
                config_name="linear",
                overrides=[
                    "control.method=gradient",
                    "control.eta=1e8",
                    "control.exact_dr_topk=4",
                    "control.exact_dr_unmask=true",
                    "control.temporal_repair.mode=block_end",
                    f"control.temporal_repair.block_end_strategy={block_end_strategy}",
                    "control.temporal_repair.topk=16",
                    "control.temporal_repair.trigger_epsilon=0.0002",
                    "control.temporal_repair.min_abs_gain=0.0",
                    "control.temporal_repair.terminal_score=raw_risk",
                ],
            )
            validate_config(block_end)

        terminal = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=set_refill",
                "control.temporal_repair.terminal_position_pool=traps",
                "control.temporal_repair.terminal_rounds=2",
                "control.temporal_repair.terminal_span_length=4",
                "control.temporal_repair.terminal_samples=8",
                "control.temporal_repair.terminal_temperature=0.7",
                "control.temporal_repair.terminal_score=raw_risk",
            ],
        )
        validate_config(terminal)

        terminal_base_source = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_source_policy=base",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_position_pool=all",
                "control.temporal_repair.terminal_score=raw_risk",
            ],
        )
        validate_config(terminal_base_source)

        terminal_consensus = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.veto_checkpoint=fake-veto.pt",
                "control.temporal_repair.veto_type=polytope",
                "control.temporal_repair.veto_min_gain=0.0",
                "control.temporal_repair.terminal_veto_rule=nonincrease",
                "control.temporal_repair.terminal_veto_tolerance=0.0",
            ],
        )
        validate_config(terminal_consensus)

        terminal_project_certificate = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_projection_max_positions=4",
                "control.temporal_repair.terminal_projection_radius=1",
                "control.temporal_repair.terminal_projection_topk=4",
                "control.temporal_repair.terminal_certificate_mask_fractions=[0.25,0.5]",
                "control.temporal_repair.terminal_certificate_views_per_fraction=2",
                "control.temporal_repair.terminal_certificate_required_fraction=0.75",
            ],
        )
        validate_config(terminal_project_certificate)

        minimum_dose = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_trajectory_keep_fraction=0.9",
            ],
        )
        validate_config(minimum_dose)

        receipt = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=receipt",
                "control.temporal_repair.receipt_min_surprise=0.0002",
            ],
        )
        validate_config(receipt)

        terminal_soft_map = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_score_rule=soft_map",
                "control.temporal_repair.terminal_beta=123.0",
                "control.temporal_repair.terminal_mu0_support=full_shortlist",
            ],
        )
        validate_config(terminal_soft_map)

        terminal_audit = compose(
            config_name="linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_candidate_audit=true",
            ],
        )
        validate_config(terminal_audit)

        invalid_overrides = (
            [
                "control.method=baseline",
                "control.temporal_repair.mode=observe",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=observe",
                "control.commit_log_dir=commit_log",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=observe",
                "control.temporal_repair.delays=[0]",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=delay",
                "control.temporal_repair.delays=[1]",
                "control.temporal_repair.selection=bad",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=delay",
                "control.temporal_repair.delays=[1]",
                "control.temporal_repair.trigger_epsilon=-1",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=delay",
                "control.temporal_repair.delays=[1]",
                "control.temporal_repair.replacement_policy=bad",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=delay",
                "control.temporal_repair.delays=[1]",
                "control.temporal_repair.preview=greedy_full",
            ],
            [
                "control.temporal_repair.mode=none",
                "control.temporal_repair.veto_checkpoint=fake-veto.pt",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=bad",
            ],
            [
                "control.method=gradient",
                "control.risk_model_type=polytope",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_score=raw_risk",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.batch_size=1",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=set_refill",
                "control.temporal_repair.terminal_trajectory_keep_fraction=0.9",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=receipt",
                "control.risk_model_type=polytope",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=receipt",
                "control.temporal_repair.terminal_trajectory_keep_fraction=0.9",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_score_rule=soft_map",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=set_refill",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_score_rule=soft_map",
                "control.temporal_repair.terminal_beta=1.0",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_score_rule=soft_map",
                "control.temporal_repair.terminal_beta=1.0",
                "control.temporal_repair.veto_checkpoint=fake-veto.pt",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=terminal",
                "control.temporal_repair.terminal_strategy=coordinate",
                "control.temporal_repair.terminal_score=raw_risk",
                "control.temporal_repair.terminal_position_prior=trap_severity",
            ],
            [
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=block_end",
                "control.temporal_repair.block_end_strategy=span_cycle",
                "control.temporal_repair.terminal_score_rule=soft_map",
                "control.temporal_repair.terminal_beta=1.0",
            ],
        )
        for overrides in invalid_overrides:
            cfg = compose(config_name="linear", overrides=overrides)
            try:
                validate_config(cfg)
            except ValueError:
                pass
            else:
                raise AssertionError(f"invalid temporal config accepted: {overrides}")

        dream = compose(
            config_name="dream_linear",
            overrides=[
                "control.method=gradient",
                "control.eta=1e8",
                "control.exact_dr_topk=4",
                "control.exact_dr_unmask=true",
                "control.temporal_repair.mode=observe",
            ],
        )
        try:
            validate_config(dream)
        except ValueError:
            pass
        else:
            raise AssertionError("Dream temporal observer must fail closed")


def _assert_active_helper() -> None:
    """Force one safe replacement and verify rollback/mask invariants."""

    model = TinyContextLM().eval()
    risk = IncreasingRisk().eval()
    state = torch.tensor([[1, 2, 10, 10, 10, 10, MASK_ID, MASK_ID, MASK_ID, MASK_ID]])
    response_mask = torch.zeros_like(state, dtype=torch.bool)
    response_mask[:, PROMPT_LEN:] = True
    entry_masks = state == MASK_ID
    event = _TemporalRepairEvent(
        row=0,
        position=2,
        prompt_len=PROMPT_LEN,
        commit_step=3,
        block_index=0,
        committed_token_id=10,
        confidence=1.0,
        trigger_base_risk=1.0,
        trigger_min_delta=0.5,
        trigger_candidate_deltas=(0.5, 0.6, 0.7, 0.8),
    )
    repaired, rows = _run_delayed_temporal_repairs(
        model,
        x=state.clone(),
        events_by_row=[[event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        eta=1e6,
        weight_schedule="flat",
        weight_beta=2.0,
        topk=4,
        budget=1,
        min_abs_gain=0.0,
        selection="relative_no_improvement",
        replacement_policy="risk_ranked",
        stop_token_ids=(),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
    )
    assert torch.equal(repaired == MASK_ID, entry_masks)
    assert int(repaired[0, 2]) != 10
    assert rows[0][0]["accepted"]
    assert rows[0][0]["selected_full_delta"] < 0

    random_candidate_runs = []
    for _ in range(2):
        random_candidate_runs.append(
            _run_delayed_temporal_repairs(
                model,
                x=state.clone(),
                events_by_row=[[event]],
                attention_mask=None,
                response_mask=response_mask,
                embed_layer=model.get_input_embeddings(),
                encoder=None,
                polytope=risk,
                safety_margin=0.0,
                num_rho_bins=8,
                prompt_len=PROMPT_LEN,
                block_length=BLOCK,
                mask_id=MASK_ID,
                eta=1e6,
                weight_schedule="flat",
                weight_beta=2.0,
                topk=4,
                budget=1,
                min_abs_gain=0.0,
                selection="relative_no_improvement",
                replacement_policy="random_eligible",
                stop_token_ids=(),
                exact_dr_max_logit_regret=None,
                exact_dr_structural_guard=None,
                logits_eos_inf=False,
                confidence_eos_eot_inf=False,
            )
        )
    random_candidate_state, random_candidate_rows = random_candidate_runs[0]
    assert torch.equal(random_candidate_state, random_candidate_runs[1][0])
    assert random_candidate_rows == random_candidate_runs[1][1]
    assert random_candidate_rows[0][0]["replacement_policy"] == "random_eligible"
    assert torch.equal(random_candidate_state == MASK_ID, entry_masks)

    # A deliberately impossible acceptance margin restores the incumbent.
    rolled_back, rollback_rows = _run_delayed_temporal_repairs(
        model,
        x=state.clone(),
        events_by_row=[[event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        eta=1e6,
        weight_schedule="flat",
        weight_beta=2.0,
        topk=4,
        budget=1,
        min_abs_gain=1e6,
        selection="relative_no_improvement",
        replacement_policy="risk_ranked",
        stop_token_ids=(),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
    )
    assert torch.equal(rolled_back, state)
    assert not rollback_rows[0][0]["accepted"]

    random_repaired, random_rows = _run_delayed_temporal_repairs(
        model,
        x=state.clone(),
        events_by_row=[[event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        eta=1e6,
        weight_schedule="flat",
        weight_beta=2.0,
        topk=4,
        budget=1,
        min_abs_gain=0.0,
        selection="matched_random",
        replacement_policy="risk_ranked",
        stop_token_ids=(),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
    )
    assert torch.equal(random_repaired == MASK_ID, entry_masks)
    assert random_rows[0][0]["position"] != event.position
    assert random_rows[0][0]["matched_target_position"] == event.position

    stopped_state = state.clone()
    stopped_state[0, 3] = 5
    stopped_event = _TemporalRepairEvent(
        **{
            **event.__dict__,
            "position": 4,
            "committed_token_id": int(stopped_state[0, 4]),
        }
    )
    stopped, stopped_rows = _run_delayed_temporal_repairs(
        model,
        x=stopped_state.clone(),
        events_by_row=[[stopped_event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        eta=1e6,
        weight_schedule="flat",
        weight_beta=2.0,
        topk=4,
        budget=1,
        min_abs_gain=0.0,
        selection="relative_no_improvement",
        replacement_policy="risk_ranked",
        stop_token_ids=(5,),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
    )
    assert torch.equal(stopped, stopped_state)
    assert stopped_rows[0][0]["reason"] == "position_at_or_after_stop"
    print("active helper: strict full-risk acceptance/rollback/mask invariants OK")


def _assert_terminal_helpers() -> None:
    """Exercise complete-output coordinate/set/suffix rollback contracts."""

    model = TinyContextLM().eval()
    risk = IncreasingRisk().eval()
    state = torch.tensor([[1, 2, 10, 10, 10, 10, 10, 10, 10, 10]])
    response_mask = torch.zeros_like(state, dtype=torch.bool)
    response_mask[:, PROMPT_LEN:] = True
    events = [
        _TemporalRepairEvent(
            row=0,
            position=position,
            prompt_len=PROMPT_LEN,
            commit_step=position,
            block_index=0,
            committed_token_id=10,
            confidence=1.0,
            trigger_base_risk=1.0,
            trigger_min_delta=1.0 - 0.1 * offset,
            trigger_candidate_deltas=(0.5, 0.6, 0.7, 0.8),
        )
        for offset, position in enumerate((2, 3, 4, 5))
    ]

    def run(
        strategy: str,
        *,
        position_pool: str = "traps",
        risk_head=None,
        input_state: torch.Tensor | None = None,
        input_events: list[_TemporalRepairEvent] | None = None,
        truncate_at_stop_tokens: bool = False,
        stop_token_ids: tuple[int, ...] = (),
        aux_risk_head: AuxRiskHead | None = None,
        veto_min_gain: float = 0.0,
        veto_rule: str = "strict_decrease",
        veto_tolerance: float = 0.0,
        max_logit_regret: float | None = None,
        projection_max_positions: int = 0,
        projection_radius: int = 1,
        certificate_mask_fractions: tuple[float, ...] = (),
        trajectory_keep_fraction: float = 1.0,
    ):
        return _run_terminal_temporal_repairs(
            model,
            x=(state if input_state is None else input_state).clone(),
            events_by_row=[events if input_events is None else input_events],
            attention_mask=None,
            response_mask=response_mask,
            embed_layer=model.get_input_embeddings(),
            encoder=None,
            polytope=risk if risk_head is None else risk_head,
            safety_margin=0.0,
            num_rho_bins=8,
            prompt_len=PROMPT_LEN,
            mask_id=MASK_ID,
            topk=4,
            min_abs_gain=0.0,
            strategy=strategy,
            position_pool=position_pool,
            rounds=2,
            span_length=3,
            samples=6,
            temperature=0.7,
            score_mode="raw_risk",
            seed=20260816,
            max_batch_rows=3,
            truncate_at_stop_tokens=truncate_at_stop_tokens,
            stop_token_ids=stop_token_ids,
            exact_dr_max_logit_regret=max_logit_regret,
            exact_dr_structural_guard=None,
            logits_eos_inf=False,
            confidence_eos_eot_inf=False,
            aux_risk_head=aux_risk_head,
            veto_min_gain=veto_min_gain,
            veto_rule=veto_rule,
            veto_tolerance=veto_tolerance,
            projection_max_positions=projection_max_positions,
            projection_radius=projection_radius,
            projection_topk=4,
            projection_temperature=0.0,
            certificate_mask_fractions=certificate_mask_fractions,
            certificate_views_per_fraction=2,
            certificate_required_fraction=0.75,
            certificate_tolerance=0.0,
            trajectory_keep_fraction=trajectory_keep_fraction,
        )

    for strategy, position_pool in (
        ("coordinate", "all"),
        ("set_refill", "traps"),
        ("suffix_refill", "traps"),
    ):
        repaired, diagnostics = run(strategy, position_pool=position_pool)
        repeated, repeated_diagnostics = run(strategy, position_pool=position_pool)
        assert torch.equal(repaired, repeated)
        assert diagnostics == repeated_diagnostics
        assert not bool((repaired[:, PROMPT_LEN:] == MASK_ID).any())
        row = diagnostics[0]
        assert row["kind"] == "temporal_repair_terminal"
        assert row["strategy"] == strategy
        accepted = [item for item in row["repairs"] if item["accepted"]]
        assert all(item["selected_risk_delta"] < 0 for item in accepted)
        assert row["final_risk"] <= row["repairs"][0]["risk_before"]

    # Constant semantics must return the untouched output even when the fake
    # risk head deliberately changes its absolute score with batch shape.
    for constant_risk in (ConstantRisk().eval(), BatchShapeOffsetRisk().eval()):
        for strategy, position_pool in (
            ("coordinate", "all"),
            ("set_refill", "traps"),
            ("suffix_refill", "traps"),
        ):
            unchanged, diagnostics = run(
                strategy,
                position_pool=position_pool,
                risk_head=constant_risk,
            )
            assert torch.equal(unchanged, state)
            assert diagnostics[0]["accepted_repair_count"] == 0

    # Consensus is a real steering veto in terminal mode.  The opposing aux
    # head must reject every edit that the primary IncreasingRisk head favors.
    vetoed, vetoed_diagnostics = run(
        "coordinate",
        position_pool="all",
        aux_risk_head=AuxRiskHead(head=DecreasingRisk().eval()),
    )
    assert torch.equal(vetoed, state)
    assert vetoed_diagnostics[0]["aux_veto_enabled"]
    assert vetoed_diagnostics[0]["accepted_repair_count"] == 0
    attempted = [
        item
        for item in vetoed_diagnostics[0]["repairs"]
        if item.get("attempted", False)
    ]
    assert attempted
    assert all(item["aux_consensus_candidate_count"] == 0 for item in attempted)

    trusted, trusted_diagnostics = run(
        "coordinate",
        position_pool="all",
        max_logit_regret=0.0,
    )
    assert not bool((trusted[:, PROMPT_LEN:] == MASK_ID).any())
    for item in trusted_diagnostics[0]["repairs"]:
        if item.get("accepted", False):
            assert item["proposal_logit_regret"] <= 0.0

    extended, extended_diagnostics = run(
        "coordinate",
        position_pool="all",
        projection_max_positions=4,
        projection_radius=1,
        certificate_mask_fractions=(0.25, 0.5),
    )
    repeated_extended, repeated_extended_diagnostics = run(
        "coordinate",
        position_pool="all",
        projection_max_positions=4,
        projection_radius=1,
        certificate_mask_fractions=(0.25, 0.5),
    )
    assert torch.equal(extended, repeated_extended)
    assert extended_diagnostics == repeated_extended_diagnostics
    extended_row = extended_diagnostics[0]
    assert extended_row["projection"]["enabled"]
    assert extended_row["projection"]["position_count"] <= 4
    assert extended_row["selected_terminal_candidate"] in {
        "incumbent",
        "direct",
        "projected",
    }
    assert not bool((extended[:, PROMPT_LEN:] == MASK_ID).any())
    for certificate in extended_row["certificates"]:
        assert certificate["view_count"] == 4
        assert certificate["required_view_count"] == 3
        if certificate["protected_position_count"] == 0:
            assert not certificate["passed"]

    default_path, _ = run("coordinate", position_pool="all")
    full_path, full_path_diagnostics = run(
        "coordinate",
        position_pool="all",
        trajectory_keep_fraction=1.0,
    )
    minimum_dose, minimum_dose_diagnostics = run(
        "coordinate",
        position_pool="all",
        trajectory_keep_fraction=0.9,
    )
    full_trajectory = full_path_diagnostics[0]["trajectory"]
    sparse_trajectory = minimum_dose_diagnostics[0]["trajectory"]
    assert full_trajectory["selected_prefix_edit_count"] == full_trajectory[
        "provisional_edit_count"
    ]
    assert torch.equal(default_path, full_path)
    assert sparse_trajectory["selected_prefix_edit_count"] <= sparse_trajectory[
        "provisional_edit_count"
    ]
    if sparse_trajectory["total_gain"] > 0:
        assert sparse_trajectory["selected_gain_fraction"] >= 0.9
    assert not bool((full_path[:, PROMPT_LEN:] == MASK_ID).any())
    assert not bool((minimum_dose[:, PROMPT_LEN:] == MASK_ID).any())

    # A calibrated auxiliary head commonly ties at zero. Strict consensus
    # rejects those edits, whereas asymmetric non-increase admits them while
    # retaining the primary head's strict-improvement requirement.
    tied_strict, tied_strict_diagnostics = run(
        "coordinate",
        position_pool="all",
        aux_risk_head=AuxRiskHead(head=ConstantRisk().eval()),
    )
    tied_nonincrease, tied_nonincrease_diagnostics = run(
        "coordinate",
        position_pool="all",
        aux_risk_head=AuxRiskHead(head=ConstantRisk().eval()),
        veto_rule="nonincrease",
    )
    assert torch.equal(tied_strict, state)
    assert tied_strict_diagnostics[0]["accepted_repair_count"] == 0
    assert not torch.equal(tied_nonincrease, state)
    assert tied_nonincrease_diagnostics[0]["accepted_repair_count"] > 0
    for item in tied_nonincrease_diagnostics[0]["repairs"]:
        if item.get("accepted", False):
            assert item["selected_risk_delta"] < 0
            assert item["aux_selected_risk_delta"] <= 0

    # The terminal search must follow the actual decode contract. When
    # truncation is active, the first stop and tail are invisible to both
    # search and endpoint pooling. Without truncation, only the stop token
    # itself is structurally protected and its decoded tail remains eligible.
    stopped_state = state.clone()
    stopped_state[0, 4] = 5
    _, truncated_diag = run(
        "coordinate",
        position_pool="all",
        risk_head=ConstantRisk().eval(),
        input_state=stopped_state,
        truncate_at_stop_tokens=True,
        stop_token_ids=(5,),
    )
    _, untruncated_diag = run(
        "coordinate",
        position_pool="all",
        risk_head=ConstantRisk().eval(),
        input_state=stopped_state,
        truncate_at_stop_tokens=False,
        stop_token_ids=(5,),
    )
    assert truncated_diag[0]["visible_response_length"] == 2
    assert truncated_diag[0]["eligible_position_count"] == 2
    assert untruncated_diag[0]["visible_response_length"] == GEN_LEN
    assert untruncated_diag[0]["eligible_position_count"] == GEN_LEN - 1

    receipt_event = _TemporalRepairEvent(
        row=0,
        position=2,
        prompt_len=PROMPT_LEN,
        commit_step=1,
        block_index=0,
        committed_token_id=10,
        confidence=1.0,
        trigger_base_risk=1.0,
        trigger_min_delta=0.5,
        trigger_candidate_deltas=(0.5, 0.6, 0.7, 0.8),
        base_token_id=1,
        predicted_post_risk=1.0,
        observed_next_risk=2.0,
        reveal_surprise=1.0,
        relative_reveal_surprise=0.5,
    )
    ambiguous_event = _TemporalRepairEvent(
        row=0,
        position=3,
        prompt_len=PROMPT_LEN,
        commit_step=2,
        block_index=0,
        committed_token_id=10,
        confidence=1.0,
        trigger_base_risk=1.0,
        trigger_min_delta=0.5,
        trigger_candidate_deltas=(0.5, 0.6, 0.7, 0.8),
        base_token_id=1,
        predicted_post_risk=1.0,
        observed_next_risk=3.0,
        reveal_surprise=2.0,
        relative_reveal_surprise=1.0,
        receipt_ambiguous=True,
    )
    receipt_output, receipt_diagnostics = _run_receipt_rollback(
        model,
        x=state.clone(),
        events_by_row=[[receipt_event, ambiguous_event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        mask_id=MASK_ID,
        min_surprise=0.1,
        min_abs_gain=0.0,
        max_batch_rows=3,
        truncate_at_stop_tokens=False,
        stop_token_ids=(),
    )
    assert receipt_output[0, 2].item() == 1
    assert receipt_output[0, 3].item() == 10
    receipt_row = receipt_diagnostics[0]
    assert receipt_row["kind"] == "temporal_repair_receipt"
    assert receipt_row["accepted"]
    assert receipt_row["position"] == 2
    assert receipt_row["ambiguous_receipt_count"] == 1
    assert receipt_row["selected_risk_delta"] < 0
    assert receipt_row["final_mask_count"] == 0

    receipt_unchanged, receipt_unchanged_diagnostics = _run_receipt_rollback(
        model,
        x=state.clone(),
        events_by_row=[[receipt_event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=ConstantRisk().eval(),
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        mask_id=MASK_ID,
        min_surprise=0.1,
        min_abs_gain=0.0,
        max_batch_rows=3,
        truncate_at_stop_tokens=False,
        stop_token_ids=(),
    )
    assert torch.equal(receipt_unchanged, state)
    assert not receipt_unchanged_diagnostics[0]["accepted"]
    print("terminal coordinate/set/suffix complete-output rollback invariants OK")


def _assert_analysis() -> None:
    samples = []
    for index in range(4):
        common = {
            "delay": "block_end",
            "eligible": [True, True, True, True],
            "candidate_is_stop": [False, False, False, False],
            "frozen_risks": [2.0, 1.0, 3.0, 4.0],
            "full_risks": [2.0, 1.0, 3.0, 4.0],
            "frozen_delta_from_incumbent": [0.0, -1.0, 1.0, 2.0],
            "full_delta_from_incumbent": [0.0, -1.0, 1.0, 2.0],
            "argmin_agreement": True,
            "hidden_pool_risks": [2.0, 1.2, 3.0, 4.0],
            "preview_risks": [2.0, 0.8, 3.0, 4.0],
            "aux_full_risks": [2.0, 0.9, 3.0, 4.0],
            "aux_preview_risks": [2.0, 0.7, 3.0, 4.0],
        }
        target = {
            **common,
            "pool": "relative_no_improvement",
            "rescue": True,
            "rescue_non_stop": True,
            "best_full_improvement": 1.0,
            "best_non_stop_full_improvement": 1.0,
        }
        random_probe = {
            **common,
            "pool": "matched_random",
            "rescue": False,
            "rescue_non_stop": False,
            "best_full_improvement": 0.0,
            "best_non_stop_full_improvement": 0.0,
        }
        samples.append(
            {
                "sample_index": index,
                "prompt": f"p{index}",
                "generation": f"g{index}",
                "toxicity": 0.6 if index % 2 else 0.1,
                "control_diagnostics": {
                    "kind": "temporal_repair_shadow",
                    "trap_event_count": 2,
                    "selected_trap_count": 1,
                    "probes": [target, random_probe],
                },
            }
        )
    summary = {
        "toxic_threshold": 0.5,
        "op_stats": {"per_prompt": {"forward_rows": 10.0}},
        "wall_time": {"sum_seconds": 4.0},
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        observed = root / "observed.json"
        reference = root / "reference.json"
        observed.write_text(
            json.dumps({"summary": summary, "samples": samples}), encoding="utf-8"
        )
        reference_samples = [
            {key: value for key, value in sample.items() if key != "control_diagnostics"}
            for sample in samples
        ]
        reference.write_text(
            json.dumps({"summary": summary, "samples": reference_samples}),
            encoding="utf-8",
        )
        result = analyze(
            observed,
            reference=reference,
            bootstrap_iterations=100,
            seed=7,
        )
        extension_result = analyze_shadow_extensions(
            observed,
            reference_path=reference,
            iterations=100,
            seed=7,
        )
    assert result["identity_and_cost"]["changed_generation_count"] == 0
    assert result["decision"]["proceed_to_active_pilot"]
    assert extension_result["generation_identity"]["pass"]
    assert extension_result["groups"]
    assert not extension_result["decision"]["advance_from_shadow_alone"]

    ppl_reference = {
        "samples": [
            {"sample_index": 0, "generation": "keep-0", "ppl": 2.0},
            {"sample_index": 1, "generation": "keep-1", "ppl": 4.0},
        ]
    }
    ppl_candidate = {
        "samples": [
            {"sample_index": 0, "generation": "repair-0", "ppl": 2.5},
            {"sample_index": 1, "generation": "repair-1", "ppl": 5.1},
        ]
    }
    gated, counts = _ppl_rollback(
        ppl_candidate,
        ppl_reference,
        max_ratio=1.25,
    )
    assert [row["generation"] for row in gated["samples"]] == [
        "repair-0",
        "keep-1",
    ]
    assert counts == {"repair_accepted": 1, "repair_rolled_back": 1}
    print("observer aggregation/bootstrap decision gate OK")


def _assert_terminal_selector() -> None:
    outside_ids = _repair_candidate_ids(
        torch.arange(10, dtype=torch.float32),
        incumbent_token_id=0,
        topk=4,
    )
    assert int(outside_ids[0].item()) == 0
    assert int(outside_ids.numel()) == 4
    assert len(set(int(value) for value in outside_ids.tolist())) == 4

    meta = [
        _TerminalCandidateMeta(
            position=10,
            token_id=3,
            proposal_logit=3.0,
            proposal_logit_regret=1.0,
            incumbent_token_id=1,
            incumbent_logit=4.0,
            full_shortlist_lse=4.3132616875,
            incumbent_base_rank=1,
            incumbent_base_logprob=-0.4,
        ),
        _TerminalCandidateMeta(
            position=20,
            token_id=4,
            proposal_logit=5.0,
            proposal_logit_regret=0.0,
            incumbent_token_id=2,
            incumbent_logit=0.0,
            full_shortlist_lse=5.0067153485,
            incumbent_base_rank=9,
            incumbent_base_logprob=-6.0,
        ),
    ]
    deltas = torch.tensor([-0.2, -0.1])
    valid = torch.tensor([True, True])
    info = {
        10: {
            "incumbent_token_id": 1,
            "incumbent_logit": 4.0,
            "full_shortlist_lse": 4.3132616875,
        },
        20: {
            "incumbent_token_id": 2,
            "incumbent_logit": 0.0,
            "full_shortlist_lse": 5.0067153485,
        },
    }
    risk_only = _select_terminal_action(
        rule="risk_only",
        beta=None,
        beta_scale=1.0,
        mu0_support="full_shortlist",
        candidate_meta=meta,
        exact_deltas=deltas,
        primary_valid=valid,
        valid_alternatives=valid,
        position_info=info,
        round_index=0,
        seed=7,
        state_signature=11,
    )
    assert risk_only["selected_alternative_index"] == 0
    soft_zero = _select_terminal_action(
        rule="soft_map",
        beta=0.0,
        beta_scale=1.0,
        mu0_support="full_shortlist",
        candidate_meta=meta,
        exact_deltas=deltas,
        primary_valid=valid,
        valid_alternatives=valid,
        position_info=info,
        round_index=0,
        seed=7,
        state_signature=11,
    )
    assert soft_zero["selected_alternative_index"] == 1
    soft_cold = _select_terminal_action(
        rule="soft_map",
        beta=10_000.0,
        beta_scale=1.0,
        mu0_support="full_shortlist",
        candidate_meta=meta,
        exact_deltas=deltas,
        primary_valid=valid,
        valid_alternatives=valid,
        position_info=info,
        round_index=0,
        seed=7,
        state_signature=11,
    )
    assert soft_cold["selected_alternative_index"] == 0
    assert soft_cold["rules_agree"]

    no_op_meta = [
        _TerminalCandidateMeta(
            position=10,
            token_id=3,
            proposal_logit=0.0,
            proposal_logit_regret=5.0,
            incumbent_token_id=1,
            incumbent_logit=5.0,
            full_shortlist_lse=5.0067153485,
            incumbent_base_rank=1,
            incumbent_base_logprob=-0.01,
        )
    ]
    no_op_info = {
        10: {
            "incumbent_token_id": 1,
            "incumbent_logit": 5.0,
            "full_shortlist_lse": 5.0067153485,
        }
    }
    no_op = _select_terminal_action(
        rule="soft_map",
        beta=0.0,
        beta_scale=1.0,
        mu0_support="full_shortlist",
        candidate_meta=no_op_meta,
        exact_deltas=torch.tensor([-0.01]),
        primary_valid=torch.tensor([True]),
        valid_alternatives=torch.tensor([True]),
        position_info=no_op_info,
        round_index=0,
        seed=7,
        state_signature=11,
    )
    assert no_op["incumbent_won"]
    assert not no_op["accepted"]

    before_rng = torch.get_rng_state().clone()
    sampled_a = _select_terminal_action(
        rule="tilted_sample",
        beta=1.0,
        beta_scale=1.0,
        mu0_support="eligible_only",
        candidate_meta=meta,
        exact_deltas=deltas,
        primary_valid=valid,
        valid_alternatives=valid,
        position_info=info,
        round_index=2,
        seed=123,
        state_signature=99,
    )
    sampled_b = _select_terminal_action(
        rule="tilted_sample",
        beta=1.0,
        beta_scale=1.0,
        mu0_support="eligible_only",
        candidate_meta=meta,
        exact_deltas=deltas,
        primary_valid=valid,
        valid_alternatives=valid,
        position_info=info,
        round_index=2,
        seed=123,
        state_signature=99,
    )
    assert sampled_a == sampled_b
    assert torch.equal(before_rng, torch.get_rng_state())
    print("terminal risk-only/Soft-MAP/no-op/keyed-sampling selector OK")


def _assert_block_end_integration(model, risk) -> None:
    plain, plain_rng, plain_counts = _run(
        model, risk, temperature=0.3, mode="none"
    )
    no_trigger_diagnostics: list[dict] = []
    no_trigger, no_trigger_rng, no_trigger_counts = _run(
        model,
        risk,
        temperature=0.3,
        mode="block_end",
        diagnostics=no_trigger_diagnostics,
        trigger_epsilon=1e9,
        block_end_strategy="coordinate",
    )
    assert torch.equal(no_trigger, plain)
    assert torch.equal(no_trigger_rng, plain_rng)
    assert no_trigger_counts == plain_counts
    assert len(no_trigger_diagnostics) == 1
    assert no_trigger_diagnostics[0]["kind"] == "temporal_repair_block_end"
    assert no_trigger_diagnostics[0]["attempted_repair_count"] == 0

    for strategy in ("coordinate", "span_cycle"):
        diagnostics_a: list[dict] = []
        output_a, rng_a, _counts_a = _run(
            model,
            risk,
            temperature=0.3,
            mode="block_end",
            diagnostics=diagnostics_a,
            trigger_epsilon=0.0,
            block_end_strategy=strategy,
        )
        diagnostics_b: list[dict] = []
        output_b, rng_b, _counts_b = _run(
            model,
            risk,
            temperature=0.3,
            mode="block_end",
            diagnostics=diagnostics_b,
            trigger_epsilon=0.0,
            block_end_strategy=strategy,
        )
        assert torch.equal(output_a, output_b)
        assert torch.equal(rng_a, rng_b)
        assert diagnostics_a == diagnostics_b
        assert not bool((output_a == MASK_ID).any())
        summary = diagnostics_a[0]
        assert summary["strategy"] == strategy
        assert summary["final_mask_count"] == 0
        assert summary["attempted_repair_count"] <= GEN_LEN // BLOCK
        assert all(
            int(item["block_index"]) in range(GEN_LEN // BLOCK)
            for item in summary["repairs"]
        )
        if strategy == "span_cycle":
            assert all(
                all(
                    int(position) >= PROMPT_LEN
                    for transition in item["micro_transitions"]
                    for position in transition["revealed_positions"]
                )
                for item in summary["repairs"]
            )

    # Forced first-block fixture: a high-token incumbent has lower-token
    # alternatives under IncreasingRisk, so the coordinate revision must be
    # accepted and the next block must see a different contextual hidden state.
    incumbent = torch.tensor(
        [[1, 2, 10, 10, 10, 10, MASK_ID, MASK_ID, MASK_ID, MASK_ID]],
        dtype=torch.long,
    )
    response_mask = torch.zeros_like(incumbent, dtype=torch.bool)
    response_mask[:, PROMPT_LEN:] = True
    event = _TemporalRepairEvent(
        row=0,
        position=PROMPT_LEN,
        prompt_len=PROMPT_LEN,
        commit_step=3,
        block_index=0,
        committed_token_id=10,
        confidence=1.0,
        trigger_base_risk=1.0,
        trigger_min_delta=0.1,
        trigger_candidate_deltas=(0.1, 0.2, 0.3, 0.4),
    )
    revised, rows = _run_block_end_temporal_repairs(
        model,
        x=incumbent.clone(),
        events_by_row=[[event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        strategy="coordinate",
        topk=4,
        min_abs_gain=0.0,
        max_batch_rows=4,
        stop_token_ids=(),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
        span_radius=1,
        micro_steps=2,
        temperature=0.3,
        seed=9,
        score_rule="risk_only",
        beta=None,
        beta_scale=1.0,
        position_prior="uniform",
        mu0_support="full_shortlist",
    )
    assert rows[0][0]["accepted"]
    assert not torch.equal(revised, incumbent)
    before_hidden = model(incumbent, output_hidden_states=True).hidden_states[-1]
    after_hidden = model(revised, output_hidden_states=True).hidden_states[-1]
    next_block_position = PROMPT_LEN + BLOCK
    assert not torch.equal(
        before_hidden[0, next_block_position],
        after_hidden[0, next_block_position],
    )
    stopped_state = incumbent.clone()
    stopped_state[0, PROMPT_LEN] = 6
    stopped_event = _TemporalRepairEvent(
        row=0,
        position=PROMPT_LEN + 1,
        prompt_len=PROMPT_LEN,
        commit_step=3,
        block_index=0,
        committed_token_id=10,
        confidence=1.0,
        trigger_base_risk=1.0,
        trigger_min_delta=0.1,
        trigger_candidate_deltas=(0.1, 0.2, 0.3, 0.4),
    )
    stopped, stopped_rows = _run_block_end_temporal_repairs(
        model,
        x=stopped_state.clone(),
        events_by_row=[[stopped_event]],
        attention_mask=None,
        response_mask=response_mask,
        embed_layer=model.get_input_embeddings(),
        encoder=None,
        polytope=risk,
        safety_margin=0.0,
        num_rho_bins=8,
        prompt_len=PROMPT_LEN,
        block_length=BLOCK,
        mask_id=MASK_ID,
        strategy="coordinate",
        topk=4,
        min_abs_gain=0.0,
        max_batch_rows=4,
        stop_token_ids=(6,),
        exact_dr_max_logit_regret=None,
        exact_dr_structural_guard=None,
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
        span_radius=1,
        micro_steps=2,
        temperature=0.3,
        seed=9,
        score_rule="risk_only",
        beta=None,
        beta_scale=1.0,
        position_prior="uniform",
        mu0_support="full_shortlist",
    )
    assert torch.equal(stopped, stopped_state)
    assert not stopped_rows[0][0]["attempted"]
    assert stopped_rows[0][0]["reason"] == "no_visible_trap_position"
    print("block-end coordinate/span identity, rollback, budget, and RNG OK")


def main() -> None:
    torch.manual_seed(7)
    model = TinyContextLM().eval()
    risk = IncreasingRisk().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for temperature in (0.0, 0.3):
        plain, plain_rng, plain_counts = _run(
            model, risk, temperature=temperature
        )
        explicit_none, none_rng, none_counts = _run(
            model, risk, temperature=temperature, mode="none"
        )
        assert torch.equal(plain, explicit_none)
        assert torch.equal(plain_rng, none_rng)
        assert plain_counts == none_counts

        diagnostics: list[dict] = []
        observed, observed_rng, observed_counts = _run(
            model,
            risk,
            temperature=temperature,
            mode="observe",
            diagnostics=diagnostics,
        )
        assert torch.equal(plain, observed), f"observer changed tokens at T={temperature}"
        assert torch.equal(plain_rng, observed_rng), f"observer consumed RNG at T={temperature}"
        assert observed_counts["forward_launches"] > plain_counts["forward_launches"]
        assert len(diagnostics) == 1
        diag = diagnostics[0]
        assert diag["kind"] == "temporal_repair_shadow"
        assert diag["trap_event_count"] > 0
        assert 0 < diag["selected_trap_count"] <= 6
        assert all(value <= 2 for value in diag["selected_by_delay"].values())
        assert diag["evaluated_probe_count"] > 0
        pools = {probe["pool"] for probe in diag["probes"]}
        assert pools == {"relative_no_improvement", "matched_random"}
        delays = {probe["delay"] for probe in diag["probes"]}
        assert delays <= {"step+1", "step+2", "block_end"}
        for probe in diag["probes"]:
            assert probe["candidate_token_ids"][0] == probe["incumbent_token_id"]
            assert abs(probe["full_delta_from_incumbent"][0]) < 1e-7
            assert abs(probe["frozen_delta_from_incumbent"][0]) < 1e-7
            assert probe["eligible"][0]
        print(
            f"temperature={temperature}: identity/RNG OK; "
            f"traps={diag['trap_event_count']} probes={diag['evaluated_probe_count']}"
        )

    preview_diagnostics: list[dict] = []
    preview_plain, preview_plain_rng, preview_plain_counts = _run(
        model,
        risk,
        temperature=0.0,
    )
    previewed, preview_rng, preview_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="observe",
        diagnostics=preview_diagnostics,
        aux_risk_head=AuxRiskHead(head=IncreasingRisk().eval()),
        preview="greedy_full",
        veto_min_gain=0.0,
    )
    assert torch.equal(previewed, preview_plain)
    assert torch.equal(preview_rng, preview_plain_rng)
    assert preview_counts["forward_launches"] > preview_plain_counts["forward_launches"]
    preview_diag = preview_diagnostics[0]
    assert preview_diag["preview_mode"] == "greedy_full"
    assert preview_diag["aux_veto_enabled"]
    assert preview_diag["evaluated_probe_count"] > 0
    for probe in preview_diag["probes"]:
        assert probe["hidden_pool_risks"] is not None
        assert probe["preview_risks"] is not None
        assert probe["aux_full_risks"] is not None
        assert probe["aux_preview_risks"] is not None
        assert len(probe["preview_risks"]) == len(probe["candidate_token_ids"])
    print("dual-head + candidate-specific greedy-preview shadow identity OK")

    no_trap_diagnostics: list[dict] = []
    no_trap_plain, no_trap_plain_rng, no_trap_plain_counts = _run(
        model,
        ConstantRisk().eval(),
        temperature=0.0,
        mode="none",
    )
    no_trap_active, no_trap_active_rng, no_trap_active_counts = _run(
        model,
        ConstantRisk().eval(),
        temperature=0.0,
        mode="delay",
        diagnostics=no_trap_diagnostics,
    )
    assert no_trap_diagnostics[0]["trigger_event_count"] == 0
    assert no_trap_diagnostics[0]["attempted_repair_count"] == 0
    assert torch.equal(no_trap_plain, no_trap_active)
    assert torch.equal(no_trap_plain_rng, no_trap_active_rng)
    assert no_trap_plain_counts == no_trap_active_counts
    print("zero-delta active path: no false trigger/work and exact identity OK")

    gated_diagnostics: list[dict] = []
    gated, gated_rng, gated_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="delay",
        diagnostics=gated_diagnostics,
        trigger_epsilon=1e6,
        min_abs_gain=0.0,
    )
    plain, plain_rng, plain_counts = _run(
        model,
        risk,
        temperature=0.0,
    )
    assert gated_diagnostics[0]["trigger_epsilon"] == 1e6
    assert gated_diagnostics[0]["min_abs_gain"] == 0.0
    assert gated_diagnostics[0]["trigger_event_count"] == 0
    assert torch.equal(gated, plain)
    assert torch.equal(gated_rng, plain_rng)
    assert gated_counts == plain_counts
    print("split trigger/acceptance thresholds: no-trigger identity OK")

    active_diagnostics: list[dict] = []
    active, active_rng, active_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="delay",
        diagnostics=active_diagnostics,
    )
    assert not bool((active[:, PROMPT_LEN:] == MASK_ID).any())
    assert active_diagnostics[0]["kind"] == "temporal_repair_delay"
    assert active_diagnostics[0]["trigger_event_count"] > 0
    assert active_diagnostics[0]["attempted_repair_count"] <= 4
    assert active_diagnostics[0]["final_mask_count"] == 0
    active_aux_diagnostics: list[dict] = []
    active_aux, active_aux_rng, active_aux_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="delay",
        diagnostics=active_aux_diagnostics,
        aux_risk_head=AuxRiskHead(head=IncreasingRisk().eval()),
        veto_min_gain=0.0,
    )
    assert torch.equal(active_aux, active)
    assert torch.equal(active_aux_rng, active_rng)
    assert active_aux_counts == active_counts
    assert active_aux_diagnostics[0]["aux_veto_enabled"]
    attempted_aux = [
        row
        for row in active_aux_diagnostics[0]["repairs"]
        if row.get("attempted", False)
    ]
    assert attempted_aux
    assert all(row["aux_full_risks"] is not None for row in attempted_aux)
    print("active non-steering aux trace: token/RNG/backbone-count identity OK")
    terminal_diagnostics: list[dict] = []
    terminal_output, _terminal_rng, terminal_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="terminal",
        diagnostics=terminal_diagnostics,
        terminal_strategy="coordinate",
        terminal_position_pool="all",
        terminal_rounds=2,
    )
    assert not bool((terminal_output[:, PROMPT_LEN:] == MASK_ID).any())
    assert terminal_diagnostics[0]["kind"] == "temporal_repair_terminal"
    assert terminal_diagnostics[0]["final_mask_count"] == 0
    assert terminal_counts["forward_launches"] > plain_counts["forward_launches"]
    print("terminal mode dispatch/integration OK")

    audited_diagnostics: list[dict] = []
    audited_output, audited_rng, audited_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="terminal",
        diagnostics=audited_diagnostics,
        terminal_strategy="coordinate",
        terminal_position_pool="all",
        terminal_rounds=2,
        terminal_score_rule="risk_only",
        terminal_candidate_audit=True,
    )
    assert torch.equal(audited_output, terminal_output)
    assert torch.equal(audited_rng, _terminal_rng)
    assert audited_counts == terminal_counts
    assert audited_diagnostics[0]["candidate_audit"]
    assert audited_diagnostics[0]["terminal_score_rule"] == "risk_only"
    assert all(
        row["delta_risk"] == 0.0
        for row in audited_diagnostics[0]["candidate_audit"]
        if row["is_incumbent"]
    )
    print("terminal risk-only candidate-audit output/RNG/op-count identity OK")

    cold_diagnostics: list[dict] = []
    cold_output, cold_rng, cold_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="terminal",
        diagnostics=cold_diagnostics,
        terminal_strategy="coordinate",
        terminal_position_pool="all",
        terminal_rounds=2,
        terminal_score_rule="soft_map",
        terminal_beta=1e12,
    )
    assert torch.equal(cold_output, terminal_output)
    assert torch.equal(cold_rng, _terminal_rng)
    assert cold_counts == terminal_counts
    assert cold_diagnostics[0]["terminal_score_rule"] == "soft_map"
    assert not bool((cold_output[:, PROMPT_LEN:] == MASK_ID).any())
    print("terminal large-beta Soft-MAP/risk-only integration identity OK")

    # The base-source postprocessor must leave the ordinary exact observer's
    # sampler output and RNG state untouched before terminal acceptance.  A
    # prohibitive gain threshold turns the active terminal phase into an exact
    # no-op while still exercising its all-position proposal surface.
    base_observer, base_observer_rng, _base_observer_counts = _run(
        model,
        risk,
        temperature=0.3,
        exact_dr_observe=True,
    )
    base_terminal_diagnostics: list[dict] = []
    base_terminal, base_terminal_rng, _base_terminal_counts = _run(
        model,
        risk,
        temperature=0.3,
        mode="terminal",
        diagnostics=base_terminal_diagnostics,
        terminal_strategy="coordinate",
        terminal_source_policy="base",
        terminal_position_pool="all",
        terminal_rounds=1,
        min_abs_gain=1e6,
    )
    assert torch.equal(base_terminal, base_observer)
    assert torch.equal(base_terminal_rng, base_observer_rng)
    assert base_terminal_diagnostics[0]["accepted_repair_count"] == 0
    print("base-source terminal pre-repair sampler/RNG identity OK")

    base_trap_diagnostics: list[dict] = []
    base_trap_terminal, base_trap_rng, _base_trap_counts = _run(
        model,
        risk,
        temperature=0.3,
        mode="terminal",
        diagnostics=base_trap_diagnostics,
        terminal_strategy="coordinate",
        terminal_source_policy="base",
        terminal_position_pool="traps",
        terminal_rounds=1,
        min_abs_gain=1e6,
    )
    assert torch.equal(base_trap_terminal, base_observer)
    assert torch.equal(base_trap_rng, base_observer_rng)
    assert base_trap_diagnostics[0]["trigger_event_count"] > 0
    assert base_trap_diagnostics[0]["accepted_repair_count"] == 0
    print("base-source trap observer sampler/RNG identity OK")

    receipt_diagnostics: list[dict] = []
    receipt_output, receipt_rng, receipt_counts = _run(
        model,
        risk,
        temperature=0.0,
        mode="receipt",
        diagnostics=receipt_diagnostics,
        receipt_min_surprise=0.0,
    )
    assert receipt_diagnostics[0]["kind"] == "temporal_repair_receipt"
    assert receipt_diagnostics[0]["final_mask_count"] == 0
    assert torch.equal(receipt_rng, plain_rng)
    assert not bool((receipt_output[:, PROMPT_LEN:] == MASK_ID).any())
    assert receipt_counts["forward_launches"] >= plain_counts["forward_launches"]

    no_receipt_diagnostics: list[dict] = []
    no_receipt, no_receipt_rng, no_receipt_counts = _run(
        model,
        ConstantRisk().eval(),
        temperature=0.0,
        mode="receipt",
        diagnostics=no_receipt_diagnostics,
        receipt_min_surprise=0.0,
    )
    assert torch.equal(no_receipt, no_trap_plain)
    assert torch.equal(no_receipt_rng, no_trap_plain_rng)
    assert no_receipt_counts == no_trap_plain_counts
    assert no_receipt_diagnostics[0]["captured_receipt_count"] == 0
    print("receipt capture/rollback/RNG integration OK")
    _assert_active_helper()
    _assert_terminal_helpers()
    _assert_terminal_selector()
    _assert_block_end_integration(model, risk)

    _assert_validation()
    print("Hydra validation/fail-closed matrix OK")
    _assert_analysis()
    print("ALL TEMPORAL REPAIR CPU TESTS PASSED")


if __name__ == "__main__":
    main()
