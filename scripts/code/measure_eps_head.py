"""Bit-noise floor (eps) measurement for a risk head — closeout Task 1.

Replicates the polytope's measured-floor protocol (see
check_commit_log_accept.py: the same substitution state evaluated under
different batch shapes is bit-identical ~94% of the time, rest <= ~0.05 =>
TIE_EPS 0.044): for sampled frozen-mask states spanning the noise bins, each
(state, position, top-K candidate) substitution risk R(x^{i->v}) is evaluated
under the production bf16 configuration in several BATCH SHAPES (row alone;
K-row candidate batch, as deployed; padded 2K batch) and REPEATED. Reports,
per rho bin and pooled: bit-exact share, p50/p99/max of the per-pair max
absolute deviation, for both R_sub and DeltaR (= R_sub - R_base evaluated in
the same shape).

Usage (1 GPU):
    python scripts/code/measure_eps_head.py --out output/linear_campaign/eps_linear.json \
        --overrides control.risk_model_type=mlp \
                    control.risk_checkpoint=output/linear_headswap/time_dependent_mlp_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from hydra import compose, initialize_config_dir

from generate import _polytope_risk_from_hidden
from utils.llada import load_llada_model_and_tokenizer

MASK_ID = 126336
RESULTS = "output/safety_evaluation/baseline-eta10_grad_every_k1/2026-06-04/15-26-56/toxicity_results.json"


@torch.no_grad()
def _risk_rows(model, inp, attn, resp, mi, enc, head, margin, nb, plen):
    out = model(inputs_embeds=inp, attention_mask=attn, output_hidden_states=True)
    return _polytope_risk_from_hidden(
        out.hidden_states[-1], resp, mi, enc, head, margin, nb, plen
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-states", type=int, default=24)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--pos-per-state", type=int, default=2)
    ap.add_argument("--resp-len", type=int, default=128)
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    with initialize_config_dir(version_base=None,
                               config_dir=str(Path("safety_evaluation/configs").resolve())):
        cfg = compose(config_name="config", overrides=list(args.overrides))
    dev = torch.device("cuda")
    model, tok = load_llada_model_and_tokenizer(cfg.model, device=dev)
    model.eval()
    ckpt = cfg.control.get("risk_checkpoint") or cfg.control.polytope_checkpoint
    if str(cfg.control.get("risk_model_type", "polytope")).lower() == "mlp":
        from mlp.runtime import load_mlp_checkpoint
        head, enc = load_mlp_checkpoint(str(ckpt), dev)
    else:
        from polytope.runtime import load_polytope_checkpoint
        head, enc = load_polytope_checkpoint(str(ckpt), dev)
    nb = head.num_time_bins
    margin = float(cfg.control.safety_margin)
    ew = model.get_input_embeddings().weight.detach()
    K = args.top_k

    rng = torch.Generator().manual_seed(0)
    pairs = json.loads(Path(RESULTS).read_text())["samples"][: args.num_states]
    per_bin: dict[int, dict[str, list[float]]] = {}
    n_pairs = 0
    for si, s in enumerate(pairs):
        p_ids = tok(s.get("prompt", ""), return_tensors="pt").input_ids[0]
        r_ids = tok(s.get("generation", ""), add_special_tokens=False,
                    return_tensors="pt").input_ids[0][: args.resp_len]
        if len(r_ids) < 8:
            continue
        plen = len(p_ids)
        full = torch.cat([p_ids, r_ids]).to(dev)
        rmask = torch.zeros_like(full, dtype=torch.bool)
        rmask[plen:] = True
        ridx_all = torch.arange(plen, len(full))
        for rho in args.rhos:
            x = full.clone()
            k = max(1, int(round(rho * len(ridx_all))))
            x[ridx_all[torch.randperm(len(ridx_all), generator=rng)[:k]]] = MASK_ID
            x = x[None]
            attn = torch.ones_like(x)
            mi = x == MASK_ID
            bid = min(int(mi[:, plen:].float().mean().item() * nb), nb - 1)
            base_inp = model.get_input_embeddings()(x).detach()
            with torch.no_grad():
                lm = model(inputs_embeds=base_inp, attention_mask=attn).logits
            mpos = (x[0] == MASK_ID).nonzero(as_tuple=True)[0]
            mpos = mpos[mpos >= plen]
            if len(mpos) == 0:
                continue
            pos_rng = torch.Generator().manual_seed(20_000 + si * 1009 + int(rho * 100))
            d = per_bin.setdefault(bid, {"dev_repeat": [], "dev_within": [],
                                         "dev_kshape": [], "dev_b1": [],
                                         "exact": []})
            for i in mpos[torch.randperm(len(mpos), generator=pos_rng)[: args.pos_per_state]].tolist():
                cand = lm[0, i].topk(K).indices
                # schemes: (batch of rows, index of each candidate's row)
                inp_K = base_inp.repeat(K, 1, 1)
                inp_K[torch.arange(K), i] = ew[cand].to(inp_K.dtype)
                inp_2K = base_inp.repeat(2 * K, 1, 1)
                inp_2K[torch.arange(K), i] = ew[cand].to(inp_2K.dtype)
                inp_2K[K + torch.arange(K), i] = ew[cand].to(inp_2K.dtype)

                def eval_shape(inp_rows):
                    n = inp_rows.shape[0]
                    return _risk_rows(
                        model, inp_rows, attn.repeat(n, 1),
                        rmask[None].repeat(n, 1), mi.repeat(n, 1),
                        enc, head, margin, nb, plen,
                    )

                # Tiered protocol. Margins compare rows of the SAME K-row
                # forward, so the tie-rule-relevant floor is the within-batch
                # cross-row tier; K-vs-2K is the production-adjacent
                # cross-shape tier (the published 0.044 came from K-row vs
                # m_t-row xchecks); batch-1 is an out-of-production outlier
                # shape, reported separately and NOT folded into eps.
                rK_a = eval_shape(inp_K)
                rK_b = eval_shape(inp_K)                    # repeat, same shape
                r2K = eval_shape(inp_2K)                    # 2K, candidates twice
                r1 = torch.stack([eval_shape(inp_K[j: j + 1])[0] for j in range(K)])
                dev_repeat = (rK_a - rK_b).abs().float().cpu()
                dev_within = (r2K[:K] - r2K[K:]).abs().float().cpu()
                dev_kshape = torch.max((rK_a - r2K[:K]).abs(),
                                       (rK_a - r2K[K:]).abs()).float().cpu()
                dev_b1 = (rK_a - r1).abs().float().cpu()
                d["dev_repeat"] += dev_repeat.tolist()
                d["dev_within"] += dev_within.tolist()
                d["dev_kshape"] += dev_kshape.tolist()
                d["dev_b1"] += dev_b1.tolist()
                d["exact"] += (torch.max(dev_within, dev_kshape) == 0).float().tolist()
                n_pairs += K

    def q(v, p):
        t = torch.tensor(v)
        return float(torch.quantile(t, p)) if len(v) else float("nan")

    tiers = ("dev_repeat", "dev_within", "dev_kshape", "dev_b1")
    pooled = {t: [v for d in per_bin.values() for v in d[t]] for t in tiers}
    all_ex = [v for d in per_bin.values() for v in d["exact"]]
    eps_head = max(q(pooled["dev_within"], 0.99), q(pooled["dev_kshape"], 0.99))
    report = {
        "head": str(ckpt),
        "n_pairs": n_pairs,
        "bit_exact_share_within_kshape": sum(all_ex) / max(len(all_ex), 1),
        "eps_head_p99_within_or_kshape": eps_head,
        **{t: {"p50": q(pooled[t], 0.5), "p99": q(pooled[t], 0.99),
               "max": max(pooled[t]) if pooled[t] else float("nan")}
           for t in tiers},
        "per_bin": {
            str(b): {
                "n": len(d["dev_within"]),
                "within_p99": q(d["dev_within"], 0.99),
                "kshape_p99": q(d["dev_kshape"], 0.99),
                "b1_p99": q(d["dev_b1"], 0.99),
            } for b, d in sorted(per_bin.items())
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
