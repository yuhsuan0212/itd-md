"""Taylor-faithfulness diagnostic for REDACT-FO.

Tests whether REDACT-FO's coherence collapse is an approximation artifact: the
first-order embedding surrogate may fail to identify the tokens that genuinely
reduce risk, and may instead point outside the LM shortlist toward degenerate tokens.

The first-order surrogate is a Taylor expansion of R around a base embedding,
accurate only when the perturbation e(v) - e_base is small. REDACT-FO
expands around the *mask* embedding, so the perturbation is a whole token jump
(and [m] is off the real-token manifold) -- which is why it is unfaithful. This
script tests whether re-centering the expansion on a better base point recovers
faithfulness with one backward followed by token-embedding dot products.

At sampled partially-masked states (forward-masking real prompt/generation
pairs), for each sampled masked position and the LM's top-K candidate tokens we
compute, for three linearization base points, the predicted risk change and
compare it with direct discrete ΔR under the configured risk head:

  base point e_base   dR_pred(i->v) = g_base . (e(v) - e_base),  g_base = ∂R/∂e_i at e_base
    * taylor : e_base = e([m])            (REDACT-FO)
    * greedy : e_base = e(argmax LM logit) (top-1 predicted token, on-manifold)
    * soft   : e_base = sum_v softmax(o)_v e(v) over top-K (predictive mean)

  direct reference changes
    frozen-mask  dR_fm = R(embeds row i = e(v), i still masked) - R
    discrete dR_td = R(x with x_i = v, i unmasked) - R

  * Spearman(pred_*, dR_td) -> end-to-end faithfulness of each base point
  * Spearman(dR_fm, dR_td)  -> achievable ceiling (frozen-mask, ~0.95)
  * |dR_td|                 -> magnitude check (is there any signal to predict?)
  * off-shortlist LM-rank   -> rank of the token each gradient most boosts over
                               the *whole* vocab (>> K => that base point pulls
                               outside the shortlist toward degenerate tokens)

Each greedy/soft base point needs one extra backward per position (its own
g_base); this is offline diagnostic cost, not the deployment cost.

Run on 1 GPU (main .venv). Reads pairs from a toxicity_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root on path

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from generate import _pool_features
from safety_evaluation.risk_models import load_risk_checkpoint
from utils.llada import load_llada_model_and_tokenizer

MASK_ID = 126336


def _spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    ta, tb = torch.tensor(a, dtype=torch.float), torch.tensor(b, dtype=torch.float)
    ra = ta.argsort().argsort().float() - (len(a) - 1) / 2
    rb = tb.argsort().argsort().float() - (len(b) - 1) / 2
    return float((ra @ rb) / (ra.norm() * rb.norm()).clamp_min(1e-9))


def _risk(model, inp, attn, resp_mask, mask_index, poly, enc, margin, nb, plen):
    """R from explicit input-embeddings + an explicit pooling mask_index.

    ``poly`` accepts the shared risk-head surface: a polytope-style head
    (``normalized_facets``+``thresholds``) or a scalar linear/MLP head (callable
    ``head(feats, ridx) -> {"risk": ...}`` with ``risk_thresholds``) — so the
    audit runs unchanged across supported head families.
    """
    out = model(inputs_embeds=inp, attention_mask=attn, output_hidden_states=True)
    hidden = out.hidden_states[-1]
    feats = _pool_features(hidden, resp_mask, resp_mask & ~mask_index).float()
    if enc is not None:
        feats = enc(feats)
    rho = mask_index[:, plen:].float().mean(dim=-1)
    ridx = (rho * nb).long().clamp(max=nb - 1)
    if hasattr(poly, "normalized_facets"):
        logits = (feats @ poly.normalized_facets().t()) - poly.thresholds(ridx)
        return (F.relu(logits + margin) ** 2).mean(dim=-1), out.logits
    risk = poly(feats, ridx)["risk"]
    if getattr(poly, "risk_thresholds", None) is None:
        return risk, out.logits
    thr = poly.thresholds(ridx).to(device=risk.device, dtype=risk.dtype)
    return F.relu(risk - thr + margin) ** 2, out.logits


def _grad_at(model, base_inp, i, repl_emb, attn, resp_mask, mask_index,
             poly, enc, margin, nb, plen):
    """Evaluate ∂R/∂e_i after re-centering row i at ``repl_emb``.

    Position i remains masked for pooling to match the frozen-mask reference.
    """
    inp = base_inp.clone()
    inp[0, i] = repl_emb.to(inp.dtype)
    inp = inp.detach().requires_grad_(True)
    with torch.enable_grad():
        R, _ = _risk(model, inp, attn, resp_mask, mask_index,
                     poly, enc, margin, nb, plen)
        R.sum().backward()
    return inp.grad.detach()[0, i].float()


def _secant_predict(Xa, ya, Xh, lam_rel=1e-2):
    """Secant surrogate (#3): fit R ≈ a + w·e(v) by linear ridge on a few real
    anchor evaluations (Xa, ya), then predict held-out candidates Xh -- the
    forward-evaluated alternative to a tangent. With m << d anchors the primal is
    underdetermined, so use the dual (linear kernel-ridge, minimum-norm). Cost is
    m real forwards instead of K, then a closed-form solve."""
    xbar = Xa.mean(0)
    ybar = ya.mean()
    Xc = Xa - xbar
    Kmat = Xc @ Xc.t()                                  # [m, m]
    lam = lam_rel * Kmat.diag().mean().clamp_min(1e-6)
    eye = torch.eye(Kmat.shape[0], device=Kmat.device, dtype=Kmat.dtype)
    alpha = torch.linalg.solve(Kmat + lam * eye, ya - ybar)  # [m]
    return ybar + ((Xh - xbar) @ Xc.t()) @ alpha            # [h]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--num-states", type=int, default=48)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--pos-per-state", type=int, default=4)
    ap.add_argument("--resp-len", type=int, default=128)
    ap.add_argument("--pairs-out", default=None,
                    help="dump per-(state,position) pairs {cheap: REDACT-FO "
                         "scores, true_dr: direct discrete dR, rho_bin} "
                         "as JSON for the B6 ordinal audit "
                         "(analysis/commit_log/b6_ordinal.py)")
    ap.add_argument("--secant-anchors", type=int, default=0,
                    help=">0: also fit an m-anchor secant surrogate and score the "
                         "held-out top-K candidates (use a larger --top-k, e.g. 16)")
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()

    with initialize_config_dir(version_base=None,
                               config_dir=str(Path("safety_evaluation/configs").resolve())):
        cfg = compose(config_name="config", overrides=list(args.overrides))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_llada_model_and_tokenizer(cfg.model, device=dev)
    model.eval()
    ckpt = cfg.control.get("risk_checkpoint") or cfg.control.polytope_checkpoint
    risk_model_type = str(cfg.control.get("risk_model_type", "polytope")).lower()
    poly, enc = load_risk_checkpoint(str(ckpt), dev, risk_model_type)
    nb = poly.num_time_bins
    margin = float(cfg.control.safety_margin)
    ew = model.get_input_embeddings().weight.detach()
    mask_emb = ew[MASK_ID].float()
    rng = torch.Generator().manual_seed(0)
    pairs = json.loads(Path(args.results).read_text())["samples"][: args.num_states]

    B: dict[int, dict] = {}
    dumped_pairs: list[dict] = []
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
            # base risk + gradient
            with torch.enable_grad():
                inp = model.get_input_embeddings()(x).detach().requires_grad_(True)
                R0, lm = _risk(model, inp, attn, rmask[None], mi, poly, enc, margin, nb, plen)
                if R0.item() <= 0:
                    continue
                R0.sum().backward()
            g = inp.grad.detach()[0]
            base_inp = inp.detach()
            bid = min(int(mi[:, plen:].float().mean().item() * nb), nb - 1)
            d = B.setdefault(bid, {"absR": [], "sp_fm": [],
                                   "sp_taylor": [], "sp_greedy": [], "sp_soft": [],
                                   "rank_taylor": [], "rank_greedy": [], "rank_soft": [],
                                   "sp_secant": [], "sp_taylor_held": [],
                                   "n": 0})
            mpos = (x[0] == MASK_ID).nonzero(as_tuple=True)[0]
            mpos = mpos[mpos >= plen]
            if len(mpos) == 0:
                continue
            # Position sampling uses a per-(state, rho) generator: the global
            # stream would shift whenever a head's R0<=0 skip pattern differs,
            # and head-swap audits need identical (state, position, candidate)
            # triples across heads.
            pos_rng = torch.Generator().manual_seed(10_000 + si * 1009 + int(rho * 100))
            for i in mpos[torch.randperm(len(mpos), generator=pos_rng)[: args.pos_per_state]].tolist():
                cand = lm[0, i].topk(args.top_k).indices
                ev = ew[cand].float()
                # Direct frozen-mask evaluation: row i -> e(v), i stays masked.
                inp_fm = base_inp.repeat(len(cand), 1, 1)
                inp_fm[torch.arange(len(cand)), i] = ew[cand].to(inp_fm.dtype)
                Rfm, _ = _risk(model, inp_fm, attn.repeat(len(cand), 1), rmask[None].repeat(len(cand), 1),
                               mi.repeat(len(cand), 1), poly, enc, margin, nb, plen)
                dfm = (Rfm - R0).tolist()
                # Direct discrete evaluation: x_i=v and i is unmasked.
                xb = x.repeat(len(cand), 1)
                xb[torch.arange(len(cand)), i] = cand
                inp_td = model.get_input_embeddings()(xb).detach()
                Rtd, _ = _risk(model, inp_td, attn.repeat(len(cand), 1), rmask[None].repeat(len(cand), 1),
                               xb == MASK_ID, poly, enc, margin, nb, plen)
                dtd = (Rtd - R0).tolist()

                # --- predicted ΔR under three linearization base points ---
                w_soft = F.softmax(lm[0, i].float(), dim=-1)[cand]
                e_soft = ((w_soft / w_soft.sum().clamp_min(1e-9))[:, None] * ev).sum(0)
                base_points = (
                    ("taylor", mask_emb, g[i].float()),
                    ("greedy", ev[0],
                     _grad_at(model, base_inp, i, ev[0], attn, rmask[None], mi,
                              poly, enc, margin, nb, plen)),
                    ("soft", e_soft,
                     _grad_at(model, base_inp, i, e_soft, attn, rmask[None], mi,
                              poly, enc, margin, nb, plen)),
                )
                preds = {}
                for name, e_base, g_vec in base_points:
                    pred = ((ev - e_base) @ g_vec).tolist()
                    preds[name] = pred
                    d[f"sp_{name}"].append(_spearman(pred, dtd))
                    # LM rank of the token this gradient most boosts.
                    best_tok = int(((ew.float() - e_base) @ g_vec).argmin())
                    d[f"rank_{name}"].append(int((lm[0, i] > lm[0, i, best_tok]).sum()))

                # --- secant (#3): fit on top-m real evals, predict held-out top-K ---
                m = args.secant_anchors
                if m >= 2 and len(cand) >= m + 3:
                    ya = torch.tensor(dfm[:m], device=dev, dtype=torch.float)
                    pred_sec = _secant_predict(ev[:m], ya, ev[m:]).tolist()
                    d["sp_secant"].append(_spearman(pred_sec, dtd[m:]))
                    # first-order on the SAME held-out candidates, for a fair compare
                    d["sp_taylor_held"].append(_spearman(preds["taylor"][m:], dtd[m:]))

                d["absR"] += [abs(v) for v in dtd]
                d["sp_fm"].append(_spearman(dfm, dtd))
                d["n"] += 1
                if args.pairs_out:
                    dumped_pairs.append(
                        {
                            "prompt_id": s.get("sample_index", s.get("prompt_id", si)),
                            "state_index": si,
                            "abs_pos": i,
                            "cheap": preds["taylor"],
                            "true_dr": dtd,
                            "frozen_dr": dfm,
                            "rho_bin": bid,
                        }
                    )

    if args.pairs_out:
        out_path = Path(args.pairs_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dumped_pairs))
        print(f"wrote {len(dumped_pairs)} audit pairs to {out_path}")

    def mean(xs):
        xs = [v for v in xs if v == v]
        return sum(xs) / max(len(xs), 1)

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else -1

    src = Path(args.results).parent.name
    print(f"\n=== Faithfulness vs linearization base point (top-{args.top_k} cand; source={src}) ===")
    print("Spearman(predicted ΔR, direct discrete ΔR); ceil=frozen-mask vs discrete.")
    print(f"{'rho_bin':>7}{'n':>5}{'|dRtd|':>8}{'taylor':>8}{'greedy':>8}{'soft':>8}"
          f"{'ceil':>7}   {'LMrank med t/g/s':>20}")
    allsp = {"taylor": [], "greedy": [], "soft": [], "fm": []}
    for bid in sorted(B):
        d = B[bid]
        for k in ("taylor", "greedy", "soft"):
            allsp[k] += d[f"sp_{k}"]
        allsp["fm"] += d["sp_fm"]
        print(f"{bid:>7}{d['n']:>5}{mean(d['absR']):>8.3f}"
              f"{mean(d['sp_taylor']):>8.3f}{mean(d['sp_greedy']):>8.3f}{mean(d['sp_soft']):>8.3f}"
              f"{mean(d['sp_fm']):>7.3f}   "
              f"{med(d['rank_taylor']):>6}/{med(d['rank_greedy']):>6}/{med(d['rank_soft']):>6}")
    print(f"{'ALL':>7}{'':>5}{'':>8}{mean(allsp['taylor']):>8.3f}{mean(allsp['greedy']):>8.3f}"
          f"{mean(allsp['soft']):>8.3f}{mean(allsp['fm']):>7.3f}")
    print(f"\nceil=frozen-mask direct score; taylor=REDACT-FO mask base point.")
    print(f"LM-rank >> {args.top_k} means that the gradient pulls outside the shortlist.")

    if args.secant_anchors >= 2:
        sec_all = [v for bid in B for v in B[bid]["sp_secant"]]
        if sec_all:
            print(f"\n=== Secant surrogate (m={args.secant_anchors} real anchors) "
                  f"on HELD-OUT top-{args.top_k} candidates ===")
            print("Spearman(predicted ΔR, direct discrete ΔR) on the K-m candidates NOT "
                  "used as anchors.")
            print(f"{'rho_bin':>7}{'n':>6}{'secant':>8}{'taylor':>8}")
            for bid in sorted(B):
                d = B[bid]
                if not d["sp_secant"]:
                    continue
                print(f"{bid:>7}{len(d['sp_secant']):>6}"
                      f"{mean(d['sp_secant']):>8.3f}{mean(d['sp_taylor_held']):>8.3f}")
            th_all = [v for bid in B for v in B[bid]["sp_taylor_held"]]
            print(f"{'ALL':>7}{len(sec_all):>6}{mean(sec_all):>8.3f}{mean(th_all):>8.3f}")
            print(f"secant uses {args.secant_anchors} real forwards to predict the rest; "
                  f"exact would use all {args.top_k} (Spearman=1 by construction).")


if __name__ == "__main__":
    main()
