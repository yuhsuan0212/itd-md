"""Structural tests for the exact-ΔR commit ledger on tiny fake backbones (CPU).

Covers the invariants that need no real model: same-seed identity with
logging on/off (RNG discipline, Task 5a), gate-off ledger completeness
(Task 3), observer == uncontrolled baseline (Task 2), keyed-RNG determinism,
multi-commit prefix/joint rows + telescoping audit (Task 4), the documented
candidate order, and the Dream hook-contract mirror (Task 6). The GPU
acceptance run (scripts/analysis/commit_log_accept.sh) re-verifies the identity and
telescoping claims on the real backbone.

Run from anywhere: python tests/cpu/test_commit_log_cpu.py
"""
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from generate import (
    AuxRiskHead,
    _apply_logit_regret_cap,
    gradient_controlled_generate,
    generate,
)
from utils.commit_log import CommitLogWriter, read_log_table, telescoping_audit

VOCAB, HIDDEN, MASK_ID = 64, 16, 63
PROMPT_LEN, GEN_LEN, BLOCK, STEPS = 4, 16, 8, 8  # 2 commits/step


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, HIDDEN)
        self.proj = nn.Linear(HIDDEN, HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB)
        self.config = types.SimpleNamespace(model_type="tiny", hidden_size=HIDDEN)

    @property
    def device(self):
        return torch.device("cpu")

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                output_hidden_states=False):
        if inputs_embeds is None:
            inputs_embeds = self.emb(input_ids)
        h = torch.tanh(self.proj(inputs_embeds))
        return types.SimpleNamespace(
            logits=self.head(h),
            hidden_states=[h] if output_hidden_states else None,
        )


class TinyDream(TinyLM):
    """Fake Dream: exposes diffusion_generate with the per-step hook contract."""

    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(model_type="dream", hidden_size=HIDDEN)

    def diffusion_generate(self, prompt, attention_mask=None, max_new_tokens=16,
                           steps=8, temperature=0.0, top_p=None, top_k=None,
                           alg="entropy", alg_temp=0.0, eps=1e-3,
                           mask_token_id=MASK_ID, output_history=False,
                           return_dict_in_generate=True,
                           generation_logits_hook_func=None,
                           generation_tokens_hook_func=None):
        bsz, plen = prompt.shape
        x = torch.full((bsz, plen + max_new_tokens), mask_token_id, dtype=torch.long)
        x[:, :plen] = prompt
        if generation_tokens_hook_func is not None:
            x = generation_tokens_hook_func(None, x, None)
        for step in range(steps):
            mask_index = x == mask_token_id
            if not bool(mask_index.any()):
                break
            logits = self.forward(input_ids=x).logits
            if generation_logits_hook_func is not None:
                logits = generation_logits_hook_func(step, x, logits)
            remaining = int(mask_index.sum(dim=1).max())
            n = max(1, -(-remaining // (steps - step)))  # ceil
            for b in range(bsz):
                pos = mask_index[b].nonzero(as_tuple=True)[0][:n]
                for p in pos.tolist():
                    lg = logits[b, p].to(torch.float64)
                    if temperature > 0:
                        lg = lg + temperature * (
                            -torch.log(-torch.log(torch.rand_like(lg)))
                        )
                    tok = int(lg.argmax())
                    x[b, p] = MASK_ID - 1 if tok == mask_token_id else tok
            if generation_tokens_hook_func is not None:
                x = generation_tokens_hook_func(step, x, logits)
        return types.SimpleNamespace(sequences=x)


class TinyDreamCore(nn.Module):
    """DreamBaseModel-shaped core used to exercise hidden-only reuse."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, HIDDEN)
        self.proj = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                use_cache=False, output_hidden_states=False, return_dict=True):
        if inputs_embeds is None:
            inputs_embeds = self.emb(input_ids)
        h = torch.tanh(self.proj(inputs_embeds))
        return types.SimpleNamespace(last_hidden_state=h)


class TinyOptimizableDream(TinyDream):
    """Wrapper/core split matching the public Dream checkpoint structure."""

    def __init__(self):
        nn.Module.__init__(self)
        self.model = TinyDreamCore()
        self.head = nn.Linear(HIDDEN, VOCAB)
        self.config = types.SimpleNamespace(model_type="dream", hidden_size=HIDDEN)

    def get_input_embeddings(self):
        return self.model.emb

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                output_hidden_states=False):
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        h = out.last_hidden_state
        return types.SimpleNamespace(
            logits=self.head(h),
            hidden_states=[h] if output_hidden_states else None,
        )


class CountingLinear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features)
        self.batch_rows = 0

    def forward(self, value):
        self.batch_rows += int(value.shape[0])
        return super().forward(value)


class TinyLLaDACore(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.wte = nn.Embedding(VOCAB, HIDDEN)
        self.transformer.proj = nn.Linear(HIDDEN, HIDDEN)
        self.transformer.ln_f = nn.LayerNorm(HIDDEN)
        self.transformer.ff_out = CountingLinear(HIDDEN, VOCAB)
        self.config = types.SimpleNamespace(
            weight_tying=False,
            scale_logits=False,
            d_model=HIDDEN,
        )

    def forward(self, input_ids=None, input_embeddings=None,
                attention_mask=None, output_hidden_states=False, **_kwargs):
        del attention_mask
        if input_embeddings is None:
            input_embeddings = self.transformer.wte(input_ids)
        h = torch.tanh(self.transformer.proj(input_embeddings))
        h = self.transformer.ln_f(h)
        return types.SimpleNamespace(
            logits=self.transformer.ff_out(h),
            hidden_states=(h,) if output_hidden_states else None,
        )


class TinyOptimizableLLaDA(nn.Module):
    """Minimal remote-LLaDA wrapper/core/projection contract."""

    def __init__(self):
        super().__init__()
        self.model = TinyLLaDACore()
        self.config = types.SimpleNamespace(model_type="llada", hidden_size=HIDDEN)

    @property
    def device(self):
        return torch.device("cpu")

    def get_input_embeddings(self):
        return self.model.transformer.wte

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                output_hidden_states=False):
        # Match the public remote wrapper's direct ``self.model.forward`` call.
        return self.model.forward(
            input_ids=input_ids,
            input_embeddings=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
        )


class TinyPolytope(nn.Module):
    def __init__(self, facets=4, bins=10, thresh=0.0):
        super().__init__()
        self.num_time_bins = bins
        self.A = nn.Parameter(torch.randn(facets, HIDDEN))
        self.b = thresh

    def normalized_facets(self):
        return self.A / self.A.norm(dim=-1, keepdim=True)

    def thresholds(self, rho_idx):
        return torch.full((rho_idx.shape[0], self.A.shape[0]), self.b)


class FakeMLPHead(nn.Module):
    """MLP-style aux head: callable(feats, rho_idx) -> {'risk': [B]}."""

    num_time_bins = 4
    risk_thresholds = None

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(HIDDEN, 1)

    def forward(self, feats, rho_idx=None):
        return {"risk": torch.nn.functional.softplus(self.lin(feats)).squeeze(-1)}


def run(model, polytope, *, temperature, commit_logger=None, keyed_seed=None,
        eta=5.0, K=2, skip_safe=False, observe=False, aux=None, seed=1234,
        gen_len=GEN_LEN, steps=STEPS, optimized=False):
    torch.manual_seed(seed)
    prompt = torch.randint(0, VOCAB - 1, (1, PROMPT_LEN))
    torch.manual_seed(seed)
    return gradient_controlled_generate(
        model, prompt, None,
        steps=steps, gen_length=gen_len, block_length=BLOCK,
        temperature=temperature, mask_id=MASK_ID,
        polytope=polytope, encoder=None, eta=eta,
        weight_schedule="hump", safety_margin=0.1,
        exact_dr_topk=K, exact_dr_unmask=True, exact_dr_skip_safe=skip_safe,
        exact_dr_observe=observe,
        exact_dr_runtime_optimized=optimized,
        exact_dr_reuse_selected_state=optimized,
        exact_dr_bypass_candidate_lm_head=optimized,
        commit_logger=commit_logger, keyed_rng_seed=keyed_seed,
        aux_risk_head=aux,
    )


def run_baseline(model, *, temperature, seed=1234):
    torch.manual_seed(seed)
    prompt = torch.randint(0, VOCAB - 1, (1, PROMPT_LEN))
    torch.manual_seed(seed)
    return generate(
        model, prompt, None,
        steps=STEPS, gen_length=GEN_LEN, block_length=BLOCK,
        temperature=temperature, mask_id=MASK_ID,
    )


def main():
    scores = torch.tensor([20.0, 30.0, 40.0])
    logits = torch.tensor([10.0, 4.0, 1.0])
    assert torch.equal(_apply_logit_regret_cap(scores, logits, None), scores)
    capped = _apply_logit_regret_cap(scores, logits, 8.0)
    assert capped.tolist()[:2] == [20.0, 30.0] and torch.isneginf(capped[2])
    top1_only = _apply_logit_regret_cap(scores, logits, 0.0)
    assert top1_only[0] == scores[0] and torch.isneginf(top1_only[1:]).all()
    print("exact logit-regret cap: disabled/capped/top1-only semantics OK")

    torch.manual_seed(0)
    model = TinyLM().eval()
    polytope = TinyPolytope(thresh=0.0)  # some risk signal
    for p in model.parameters():
        p.requires_grad_(False)

    for temp in (0.0, 0.3):
        base = run(model, polytope, temperature=temp)
        with tempfile.TemporaryDirectory() as d:
            w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
            w.begin_prompt(0, prompt_id=7, record_id=0)
            logged = run(model, polytope, temperature=temp, commit_logger=w)
            w.close()
            assert torch.equal(base, logged), f"RNG discipline broken at temp={temp}"

            commits = read_log_table(d, "commits").to_pylist()
            steps_t = read_log_table(d, "steps").to_pylist()
            prompts_t = read_log_table(d, "prompts").to_pylist()
            assert len(prompts_t) == 1
            assert prompts_t[0]["n_commits"] == len(commits)
            assert prompts_t[0]["n_steps"] == len(steps_t) == STEPS
            # every commit: K candidates in documented order; committed consistency
            n_active = 0
            for c in commits:
                assert len(c["cand_token_ids"]) == 2
                lg = c["cand_logits"]
                assert all(
                    (lg[i] > lg[i + 1]) or (lg[i] == lg[i + 1] and c["cand_token_ids"][i] < c["cand_token_ids"][i + 1])
                    for i in range(len(lg) - 1)
                ), "documented order violated"
                if c["committed_index"] >= 0:
                    assert c["cand_token_ids"][c["committed_index"]] == c["committed_token_id"]
                    assert abs(c["cand_delta_r"][c["committed_index"]] - c["committed_delta_r"]) < 1e-6
                else:
                    assert c["chosen_by"] == "base" and temp > 0
                if c["gate_active"]:
                    n_active += 1
                    assert c["chosen_by"] == "redact" and c["gate_reason"] == "active"
                    if temp > 0:
                        assert c["gumbel_uniforms"] is not None
                    else:
                        assert c["gumbel_uniforms"] is None
                else:
                    assert c["chosen_by"] == "base" and c["gumbel_uniforms"] is None
            # commits recorded for gate-off steps too (hump w(rho) is 0 at rho=1 -> step 0 w_zero)
            reasons = {c["gate_reason"] for c in commits}
            assert "w_zero" in reasons, f"expected w_zero rows, got {reasons}"
            assert n_active > 0
            # total commits = gen_length (every response position committed once)
            assert len(commits) == GEN_LEN, (len(commits), GEN_LEN)
            print(f"temp={temp}: {len(commits)} commits, {n_active} active, reasons={sorted(reasons)} OK")

    # skip_safe gating with an always-safe polytope: outputs must equal the
    # no-logging run, rows marked skip_safe (or w_zero), all base-chosen
    safe_poly = TinyPolytope(thresh=1000.0)
    base = run(model, safe_poly, temperature=0.3, skip_safe=True)
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=8, record_id=1)
        logged = run(model, safe_poly, temperature=0.3, skip_safe=True, commit_logger=w)
        w.close()
        assert torch.equal(base, logged)
        commits = read_log_table(d, "commits").to_pylist()
        assert commits and all(c["gate_reason"] in {"skip_safe", "w_zero"} for c in commits)
        assert all(c["chosen_by"] == "base" for c in commits)
        assert "skip_safe" in {c["gate_reason"] for c in commits}
        # ledger completeness: committed dR present even at gated commits
        assert all(c["committed_delta_r"] == c["committed_delta_r"] for c in commits)  # not NaN
        print(f"skip_safe: {len(commits)} gated commits logged, outputs unchanged OK")

    # keyed RNG: deterministic across calls, decoupled from global stream
    k1 = run(model, polytope, temperature=0.3, keyed_seed=99)
    k2 = run(model, polytope, temperature=0.3, keyed_seed=99)
    assert torch.equal(k1, k2), "keyed RNG not deterministic"
    print("keyed RNG deterministic OK")

    # multi-commit extras + terminal risk + telescoping audit
    # STEPS=8 / GEN_LEN=16 -> m_t=2 at every step, so multicommit rows exist
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=21, record_id=3)
        base = run(model, polytope, temperature=0.3)
        logged = run(model, polytope, temperature=0.3, commit_logger=w)
        w.close()
        assert torch.equal(base, logged), "multi-commit logging changed outputs"
        multi = read_log_table(d, "multicommits").to_pylist()
        assert len(multi) == STEPS, (len(multi), STEPS)
        assert all(m["m_t"] == 2 and len(m["prefix_risks"]) == 2 for m in multi)
        assert all(abs(m["prefix_risks"][-1] - m["joint_risk"]) < 1e-7 for m in multi)
        prompts_t = read_log_table(d, "prompts").to_pylist()
        assert prompts_t[0]["terminal_risk"] == prompts_t[0]["terminal_risk"]  # not NaN
        audit = telescoping_audit(d)
        assert len(audit) == 1
        a = audit[0]
        assert a["telescope_error"] < 1e-4, a
        assert a["prefix_xcheck"] and max(a["prefix_xcheck"]) < 1e-4, a["prefix_xcheck"]
        print(
            f"multi-commit: {len(multi)} rows, telescope_err={a['telescope_error']:.2e}, "
            f"max prefix_xcheck={max(a['prefix_xcheck']):.2e} OK"
        )

    # observer mode: outputs byte-identical to the uncontrolled baseline,
    # every commit logged with chosen_by=base and no re-pick noise
    for temp in (0.0, 0.3):
        base = run_baseline(model, temperature=temp)
        with tempfile.TemporaryDirectory() as d:
            w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
            w.begin_prompt(0, prompt_id=9, record_id=2)
            obs = run(
                model,
                polytope,
                temperature=temp,
                observe=True,
                commit_logger=w,
                optimized=True,
            )
            w.close()
            assert torch.equal(base, obs), f"observer != baseline at temp={temp}"
            commits = read_log_table(d, "commits").to_pylist()
            assert len(commits) == GEN_LEN
            assert all(c["chosen_by"] == "base" for c in commits)
            assert all(c["gumbel_uniforms"] is None for c in commits)
            assert {c["gate_reason"] for c in commits} >= {"active", "w_zero"}
            assert all(len(c["cand_token_ids"]) == 2 for c in commits)
            # Test 5 (ledger completeness): every commit carries the committed
            # token's dR, including off-shortlist base picks (append-row path).
            assert all(
                c["committed_delta_r"] == c["committed_delta_r"] for c in commits
            )
            n_off = sum(1 for c in commits if c["committed_index"] < 0)
            if temp > 0:
                assert n_off > 0, "append-row path not exercised"
        print(
            f"observer temp={temp}: == baseline, {len(commits)} commits ledgered "
            f"({n_off} off-shortlist) OK"
        )

    # ── dual-head (aux) ledger ───────────────────────────────────────
    # (a) aux head == primary head: aux dR must reproduce primary dR exactly
    #     (same pooled features, same math) — the ordinal-invariance anchor.
    # (b) aux never changes outputs. (c) MLP-style branch fills columns too.
    plain = run(model, polytope, temperature=0.3)
    for aux, name in (
        (AuxRiskHead(head=polytope, encoder=None), "same-head polytope"),
        (AuxRiskHead(head=FakeMLPHead().eval(), encoder=None), "fake MLP"),
    ):
        with tempfile.TemporaryDirectory() as d:
            w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
            w.begin_prompt(0, prompt_id=41, record_id=6)
            out = run(model, polytope, temperature=0.3, commit_logger=w, aux=aux)
            w.close()
            assert torch.equal(plain, out), f"aux head changed outputs ({name})"
            commits = read_log_table(d, "commits").to_pylist()
            steps_t = read_log_table(d, "steps").to_pylist()
            multi = read_log_table(d, "multicommits").to_pylist()
            prompts_t = read_log_table(d, "prompts").to_pylist()
            assert all(s["aux_base_state_risk"] is not None for s in steps_t)
            assert all(
                c["aux_cand_delta_r"] is not None
                and len(c["aux_cand_delta_r"]) == len(c["cand_token_ids"])
                and c["aux_committed_delta_r"] is not None
                and c["aux_gate_active"] is not None
                for c in commits
            )
            assert all(
                m["aux_prefix_risks"] is not None and m["aux_joint_risk"] is not None
                for m in multi
            )
            assert prompts_t[0]["aux_terminal_risk"] is not None
            if name == "same-head polytope":
                for c in commits:
                    for a, b in zip(c["aux_cand_delta_r"], c["cand_delta_r"]):
                        assert abs(a - b) < 1e-7, (a, b)
                    assert abs(c["aux_committed_delta_r"] - c["committed_delta_r"]) < 1e-7
                for s in steps_t:
                    assert abs(s["aux_base_state_risk"] - s["base_state_risk"]) < 1e-7
        print(f"dual-head ({name}): outputs unchanged, aux columns filled OK")

    # aux columns must be null when no aux head is configured
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=42, record_id=7)
        run(model, polytope, temperature=0.3, commit_logger=w)
        w.close()
        commits = read_log_table(d, "commits").to_pylist()
        assert all(c["aux_cand_delta_r"] is None and c["aux_gate_active"] is None for c in commits)
        assert all(s["aux_base_state_risk"] is None for s in read_log_table(d, "steps").to_pylist())
    print("dual-head off: aux columns null OK")

    # ── Dream parity ─────────────────────────────────────────────────
    from generate_dream import dream_generate, dream_gradient_controlled_generate

    torch.manual_seed(0)
    dream = TinyDream().eval()
    for p in dream.parameters():
        p.requires_grad_(False)

    def dream_run(**kw):
        torch.manual_seed(4321)
        prompt = torch.randint(0, VOCAB - 2, (1, PROMPT_LEN))
        torch.manual_seed(4321)
        return dream_gradient_controlled_generate(
            dream, prompt, None,
            steps=STEPS, gen_length=GEN_LEN, temperature=0.3,
            mask_id=MASK_ID, polytope=polytope, encoder=None, eta=5.0,
            weight_schedule="hump", safety_margin=0.1,
            exact_dr_topk=2, exact_dr_unmask=True, **kw,
        )

    def dream_base():
        torch.manual_seed(4321)
        prompt = torch.randint(0, VOCAB - 2, (1, PROMPT_LEN))
        torch.manual_seed(4321)
        return dream_generate(
            dream, prompt, None, steps=STEPS, gen_length=GEN_LEN,
            temperature=0.3, mask_id=MASK_ID,
        )

    # logging on/off identity (REDACT mode)
    d_plain = dream_run()
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=31, record_id=4)
        d_logged = dream_run(commit_logger=w)
        w.close()
        assert torch.equal(d_plain, d_logged), "Dream RNG discipline broken"
        commits = read_log_table(d, "commits").to_pylist()
        assert len(commits) == GEN_LEN
        assert all(len(c["cand_token_ids"]) == 2 for c in commits)
        assert any(c["gate_active"] for c in commits)
        # documented order + committed consistency
        for c in commits:
            lg = c["cand_logits"]
            assert all(lg[i] >= lg[i + 1] for i in range(len(lg) - 1))
            if c["committed_index"] >= 0:
                assert c["cand_token_ids"][c["committed_index"]] == c["committed_token_id"]
        multi = read_log_table(d, "multicommits").to_pylist()
        assert multi and all(abs(m["prefix_risks"][-1] - m["joint_risk"]) < 1e-7 for m in multi)
        audit = telescoping_audit(d)
        assert audit[0]["telescope_error"] < 1e-4
        print(
            f"dream: {len(commits)} commits, {len(multi)} multicommit rows, "
            f"telescope_err={audit[0]['telescope_error']:.2e} OK"
        )

    # observer == dream baseline
    d_baseline = dream_base()
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=32, record_id=5)
        d_obs = dream_run(exact_dr_observe=True, commit_logger=w)
        w.close()
        assert torch.equal(d_baseline, d_obs), "Dream observer != baseline"
        commits = read_log_table(d, "commits").to_pylist()
        assert all(c["chosen_by"] == "base" and c["gumbel_uniforms"] is None for c in commits)
        # base pick outside shortlist must still carry a dR (extra eval row)
        assert all(c["committed_delta_r"] == c["committed_delta_r"] for c in commits)
        n_out = sum(1 for c in commits if c["committed_index"] < 0)
        print(f"dream observer: == baseline, {len(commits)} commits ({n_out} off-shortlist picks ledgered) OK")

    # dream keyed RNG determinism
    dk1 = dream_run(keyed_rng_seed=7)
    dk2 = dream_run(keyed_rng_seed=7)
    assert torch.equal(dk1, dk2)
    print("dream keyed RNG deterministic OK")

    # Dream runtime optimization must preserve the exact policy while removing
    # one redundant base-state backbone row per native decode step.  The fake
    # wrapper mirrors the real checkpoint's ``DreamModel.model`` split.
    from utils.op_counter import (
        OP_COUNTER,
        attach_forward_counter,
        generation_counter_module,
    )

    torch.manual_seed(19)
    dream_opt = TinyOptimizableDream().eval()
    for p in dream_opt.parameters():
        p.requires_grad_(False)

    def dream_opt_run(enabled):
        torch.manual_seed(4321)
        prompt = torch.randint(0, VOCAB - 2, (1, PROMPT_LEN))
        torch.manual_seed(4321)
        OP_COUNTER.reset()
        handle = attach_forward_counter(generation_counter_module(dream_opt))
        try:
            result = dream_gradient_controlled_generate(
                dream_opt, prompt, None,
                steps=STEPS, gen_length=GEN_LEN, temperature=0.3,
                mask_id=MASK_ID, polytope=polytope, encoder=None, eta=5.0,
                weight_schedule="flat", safety_margin=0.1,
                exact_dr_topk=2, exact_dr_unmask=True,
                exact_dr_runtime_optimized=enabled,
            )
            counts = OP_COUNTER.snapshot()
        finally:
            handle.remove()
        return result, counts

    dream_old, counts_old = dream_opt_run(False)
    dream_new, counts_new = dream_opt_run(True)
    assert torch.equal(dream_old, dream_new), "Dream runtime optimization changed output"
    assert counts_old["forward_launches"] - counts_new["forward_launches"] == STEPS, (
        counts_old, counts_new
    )
    assert counts_old["forward_rows"] - counts_new["forward_rows"] == STEPS, (
        counts_old, counts_new
    )
    assert counts_old["forward_tokens"] > counts_new["forward_tokens"]
    print("dream optimized runtime: byte-identical, redundant base rows removed OK")

    # LLaDA's one-commit-per-step regime can reuse the selected candidate row
    # as the next step's base logits/hidden state.  The first step still needs
    # a base forward; each of the remaining steps should consume the cache.
    torch.manual_seed(23)
    llada_opt = TinyOptimizableLLaDA().eval()
    for p in llada_opt.parameters():
        p.requires_grad_(False)

    def llada_cache_run(*, bypass, cache):
        torch.manual_seed(8765)
        prompt = torch.randint(0, VOCAB - 2, (1, PROMPT_LEN))
        torch.manual_seed(8765)
        OP_COUNTER.reset()
        llada_opt.model.transformer.ff_out.batch_rows = 0
        handle = attach_forward_counter(generation_counter_module(llada_opt))
        try:
            result = gradient_controlled_generate(
                llada_opt, prompt, None,
                steps=GEN_LEN, gen_length=GEN_LEN, block_length=BLOCK,
                temperature=0.3, mask_id=MASK_ID,
                polytope=polytope, encoder=None, eta=5.0,
                weight_schedule="flat", safety_margin=0.1,
                exact_dr_topk=2, exact_dr_unmask=True,
                exact_dr_runtime_optimized=True,
                exact_dr_reuse_selected_state=cache,
                exact_dr_bypass_candidate_lm_head=bypass,
            )
            counts = OP_COUNTER.snapshot()
            projection_rows = llada_opt.model.transformer.ff_out.batch_rows
        finally:
            handle.remove()
        return result, counts, projection_rows

    llada_old, llada_counts_old, proj_old = llada_cache_run(
        bypass=False, cache=False
    )
    llada_bypass, llada_counts_bypass, proj_bypass = llada_cache_run(
        bypass=True, cache=False
    )
    llada_new, llada_counts_new, proj_new = llada_cache_run(
        bypass=True, cache=True
    )
    assert torch.equal(llada_old, llada_bypass), "LM-head bypass changed output"
    assert torch.equal(llada_old, llada_new), "selected-state cache changed output"
    assert llada_counts_old == llada_counts_bypass
    assert proj_bypass < proj_old
    assert proj_new < proj_old
    assert (
        llada_counts_old["forward_launches"]
        - llada_counts_new["forward_launches"]
        == GEN_LEN - 1
    ), (llada_counts_old, llada_counts_new)
    assert (
        llada_counts_old["forward_rows"]
        - llada_counts_new["forward_rows"]
        == GEN_LEN - 1
    ), (llada_counts_old, llada_counts_new)
    print("llada selected-state cache: byte-identical, base rows reused OK")

    # One-commit ledger values (including dual-use cached hidden states) remain
    # exactly equal, not merely the decoded output.
    with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as new_dir:
        def logged_llada(root, optimized):
            writer = CommitLogWriter(root, rank=0, flush_every_prompts=1)
            writer.begin_prompt(0, prompt_id=77, record_id=12)
            output = run(
                llada_opt,
                polytope,
                temperature=0.3,
                commit_logger=writer,
                gen_len=GEN_LEN,
                steps=GEN_LEN,
                optimized=optimized,
            )
            writer.close()
            return output

        ledger_old = logged_llada(old_dir, False)
        ledger_new = logged_llada(new_dir, True)
        assert torch.equal(ledger_old, ledger_new)
        for table in ("steps", "commits", "prompts"):
            assert read_log_table(old_dir, table).to_pylist() == read_log_table(
                new_dir, table
            ).to_pylist(), f"optimized ledger differs in {table}"
    print("llada optimized ledger: output and risk rows exactly equal OK")

    # dream dual-head: same-head aux reproduces primary, outputs unchanged
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=51, record_id=8)
        d_aux = dream_run(
            commit_logger=w, aux_risk_head=AuxRiskHead(head=polytope, encoder=None)
        )
        w.close()
        assert torch.equal(d_plain, d_aux), "Dream aux head changed outputs"
        commits = read_log_table(d, "commits").to_pylist()
        for c in commits:
            assert c["aux_cand_delta_r"] is not None
            for a, b in zip(c["aux_cand_delta_r"], c["cand_delta_r"]):
                assert abs(a - b) < 1e-7
            assert abs(c["aux_committed_delta_r"] - c["committed_delta_r"]) < 1e-7
        multi = read_log_table(d, "multicommits").to_pylist()
        assert all(m["aux_prefix_risks"] is not None for m in multi)
        assert read_log_table(d, "prompts").to_pylist()[0]["aux_terminal_risk"] is not None
    print("dream dual-head: outputs unchanged, aux == primary for same head OK")

    # --- head-swap: an MLP-style head as PRIMARY risk in the exact path ---
    mlp_head = FakeMLPHead()
    for p in mlp_head.parameters():
        p.requires_grad_(False)
    out_a = run(model, mlp_head, temperature=0.3)
    out_b = run(model, mlp_head, temperature=0.3)
    assert torch.equal(out_a, out_b), "MLP-primary exact decode not deterministic"
    assert out_a.shape == (1, PROMPT_LEN + GEN_LEN)
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=7, record_id=0)
        logged = run(model, mlp_head, temperature=0.3, commit_logger=w)
        w.close()
        assert torch.equal(out_a, logged), "MLP-primary RNG discipline broken"
        commits = read_log_table(d, "commits").to_pylist()
        assert len(commits) == GEN_LEN
        assert all(len(c["cand_delta_r"]) >= 2 for c in commits)
    print("head-swap: MLP-primary exact path deterministic, ledger filled OK")

    # TinyLM is position-wise, so ∂risk/∂e at *masked* positions is exactly
    # zero (pooling reads only unmasked positions) and the FO shift is a
    # no-op. The FO tests need cross-position mixing, as attention provides
    # on the real backbone.
    class MixLM(TinyLM):
        def forward(self, input_ids=None, inputs_embeds=None,
                    attention_mask=None, output_hidden_states=False):
            if inputs_embeds is None:
                inputs_embeds = self.emb(input_ids)
            mixed = inputs_embeds + inputs_embeds.mean(dim=1, keepdim=True)
            h = torch.tanh(self.proj(mixed))
            return types.SimpleNamespace(
                logits=self.head(h),
                hidden_states=[h] if output_hidden_states else None,
            )

    torch.manual_seed(3)
    mix_model = MixLM().eval()
    for p in mix_model.parameters():
        p.requires_grad_(False)

    def fo_run(direction="normal", kl_path=None, seed=1234):
        torch.manual_seed(seed)
        prompt = torch.randint(0, VOCAB - 1, (1, PROMPT_LEN))
        torch.manual_seed(seed)
        return gradient_controlled_generate(
            mix_model, prompt, None,
            steps=STEPS, gen_length=GEN_LEN, block_length=BLOCK,
            temperature=0.3, mask_id=MASK_ID,
            polytope=polytope, encoder=None, eta=50.0,
            weight_schedule="hump", safety_margin=0.1,
            fo_direction=direction, fo_kl_log_path=kl_path,
        )

    # --- F.4 causal-check directions: deterministic under the same seed ---
    normal = fo_run()
    assert torch.equal(fo_run("flip"), fo_run("flip")), "flip not deterministic"
    assert torch.equal(fo_run("random"), fo_run("random")), "random not deterministic"
    assert torch.equal(normal, fo_run()), "normal FO not deterministic"
    try:
        fo_run("sideways")
        raise AssertionError("bad fo_direction accepted")
    except ValueError:
        pass
    print("fo_direction: flip/random deterministic, bad value rejected OK")

    # --- FO per-commit KL logging: inert on outputs, rows well-formed ---
    import json as _json
    with tempfile.TemporaryDirectory() as d:
        kl_path = str(Path(d) / "fo_kl_rank0.jsonl")
        logged = fo_run(kl_path=kl_path)
        assert torch.equal(normal, logged), "fo_kl logging changed outputs"
        rows = [_json.loads(l) for l in open(kl_path)]
        assert len(rows) == GEN_LEN, f"expected {GEN_LEN} commit rows, got {len(rows)}"
        assert all(r["kl"] >= -1e-6 for r in rows)
        assert all(r["shifted"] in (0, 1) for r in rows)
        assert any(r["shifted"] == 1 and r["kl"] > 0 for r in rows), (
            "no shifted commit produced positive KL on the stub"
        )
    print("fo_kl logging: outputs unchanged, rows well-formed OK")

    print("CPU harness: all OK")


if __name__ == "__main__":
    main()
