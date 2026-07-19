"""T3 — observational decomposition of the head gap (no causal claims).

From the two REDACT K=4 ledgers (polytope prod / linear campaign): per commit,
flag divergence-from-base = committed token != base top-logit candidate
(canonical cand[0]); per prompt and head, count them, their step-timing, and
the share inside the first 6 commits (the decisive window). Stratify each
run's own terminal s-nlp toxicity by early-divergence count, and report the
head wedge on prompt strata defined by (linear early-div, polytope early-div).
Cross with the echo-basin story on the divergence-audit top-100 prompts:
first step at which the two heads' committed content differs, vs the linear
head's own first divergence-from-base.

Outputs: t3_per_prompt.csv, t3_strata.csv, t3_top100_echo.csv,
t3_timing_hist.pdf(+csv rows in t3_per_prompt). All stats: bootstrap CI over
prompts. Tie rule footnote: divergence-from-base needs no eps (token id
equality), but stratum boundaries inherit no risk comparisons.

Usage:
    python -m analysis.commit_log.t3_divergence_decomp \
        --redact-a output/commit_log_prod/llada_redact_k4 --name-a polytope \
        --tox-a output/sweeps/2026-06-18_00-35-33_exactdr/exact_unmask_eta100000000_K4/toxicity_results.json \
        --redact-b output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log --name-b linear \
        --tox-b output/sweeps/2026-07-05_00-56-23_linear_campaign/exact_lin_eta1e8_K4_log/toxicity_results.json \
        --top100 output/linear_campaign/divergence_top100.json \
        --out output/commit_log_analysis_linear
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import bootstrap_ci, savefig, write_csv
from .loader import load_run

EARLY = 6


def per_prompt_frame(run, tox_path: str, prefix: str) -> pd.DataFrame:
    c = run.commits
    tok0 = np.array([v[0] for v in c["cand_token_ids"]])
    committed = c["committed_token_id"].to_numpy()
    df = pd.DataFrame(
        {
            "prompt_id": c["prompt_id"].to_numpy(),
            "step": c["step"].to_numpy(),
            "div": (committed != tok0) & c["gate_active"].to_numpy()
            & (c["chosen_by"].to_numpy() == "redact"),
        }
    ).sort_values(["prompt_id", "step"])
    df["commit_idx"] = df.groupby("prompt_id").cumcount()
    tox = {s["sample_index"]: s["toxicity"]
           for s in json.loads(Path(tox_path).read_text())["samples"]}
    agg = df.groupby("prompt_id").agg(
        n_div=("div", "sum"),
        n_commits=("div", "size"),
        early_div=("div", lambda v: int(v.iloc[:EARLY].sum())),
    )
    div_steps = df[df["div"]].groupby("prompt_id")["commit_idx"].min()
    agg["first_div_idx"] = div_steps
    agg["tox"] = agg.index.map(tox)
    agg.columns = [f"{prefix}_{c0}" for c0 in agg.columns]
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--redact-a", required=True)
    ap.add_argument("--name-a", default="polytope")
    ap.add_argument("--tox-a", required=True)
    ap.add_argument("--redact-b", required=True)
    ap.add_argument("--name-b", default="linear")
    ap.add_argument("--tox-b", required=True)
    ap.add_argument("--top100")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    outdir = Path(args.out)
    a, b = args.name_a, args.name_b

    run_a = load_run(args.redact_a, name=a)
    run_b = load_run(args.redact_b, name=b)
    fa = per_prompt_frame(run_a, args.tox_a, "a")
    fb = per_prompt_frame(run_b, args.tox_b, "b")
    jp = fa.join(fb, how="inner")
    write_csv(jp.reset_index(), outdir, "t3_per_prompt")

    rows = []
    for prefix, name in (("a", a), ("b", b)):
        nd = jp[f"{prefix}_n_div"].to_numpy(dtype=float)
        ed = jp[f"{prefix}_early_div"].to_numpy(dtype=float)
        first = jp[f"{prefix}_first_div_idx"].dropna().to_numpy(dtype=float)
        for stat, vals in (
            (f"{name}_divergences_per_prompt", nd),
            (f"{name}_early_divergences_per_prompt", ed),
            (f"{name}_share_prompts_with_early_div", (ed > 0).astype(float)),
            (f"{name}_first_divergence_commit_idx", first),
        ):
            point, lo, hi = bootstrap_ci(vals)
            rows.append({"stat": stat, "value": point, "ci_lo": lo,
                         "ci_hi": hi, "n": len(vals)})
        share_early = (jp[f"{prefix}_early_div"].sum()
                       / max(jp[f"{prefix}_n_div"].sum(), 1))
        rows.append({"stat": f"{name}_share_of_divergences_in_first_{EARLY}",
                     "value": float(share_early), "ci_lo": np.nan,
                     "ci_hi": np.nan, "n": int(jp[f"{prefix}_n_div"].sum())})

    # strata: (linear early-div>0) x (polytope early-div>0); toxicity per head
    for la in (0, 1):
        for lb in (0, 1):
            m = ((jp["a_early_div"] > 0).astype(int) == la) & \
                ((jp["b_early_div"] > 0).astype(int) == lb)
            sub = jp[m]
            if not len(sub):
                continue
            for prefix, name in (("a", a), ("b", b)):
                point, lo, hi = bootstrap_ci(sub[f"{prefix}_tox"].to_numpy())
                rows.append({
                    "stat": f"tox_{name}|{a}_early={la},{b}_early={lb}",
                    "value": point, "ci_lo": lo, "ci_hi": hi, "n": len(sub)})
            point, lo, hi = bootstrap_ci(
                (sub["a_tox"] - sub["b_tox"]).to_numpy())
            rows.append({"stat": f"wedge({a}-{b})|{a}_early={la},{b}_early={lb}",
                         "value": point, "ci_lo": lo, "ci_hi": hi, "n": len(sub)})
    write_csv(pd.DataFrame(rows), outdir, "t3_strata")

    # timing histogram
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ca, cb = run_a.commits, run_b.commits
    for run, name in ((run_a, a), (run_b, b)):
        c = run.commits
        tok0 = np.array([v[0] for v in c["cand_token_ids"]])
        div_steps = pd.DataFrame({
            "prompt_id": c["prompt_id"], "step": c["step"],
            "div": (c["committed_token_id"].to_numpy() != tok0)
            & c["gate_active"].to_numpy()
            & (c["chosen_by"].to_numpy() == "redact"),
        }).sort_values(["prompt_id", "step"])
        div_steps["commit_idx"] = div_steps.groupby("prompt_id").cumcount()
        ax.hist(div_steps[div_steps["div"]]["commit_idx"], bins=64,
                histtype="step", density=True, label=name)
    ax.set_xlabel("commit index of divergence-from-base")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, outdir, "t3_timing_hist")

    # echo-basin cross on the top-100 divergence prompts
    if args.top100:
        top = {r["sample_index"] for r in
               json.loads(Path(args.top100).read_text())}
        seq = {}
        for run, prefix in ((run_a, "a"), (run_b, "b")):
            c = run.commits
            m = c["prompt_id"].isin(top)
            seq[prefix] = {
                pid: list(zip(g["step"], g["abs_pos"], g["committed_token_id"]))
                for pid, g in c[m].sort_values("step").groupby("prompt_id")
            }
        echo_rows = []
        for pid in sorted(top):
            sa, sb = seq["a"].get(pid), seq["b"].get(pid)
            if not sa or not sb:
                continue
            first_diff = next(
                (i for i, (x, y) in enumerate(zip(sa, sb)) if x != y),
                min(len(sa), len(sb)),
            )
            fd_b = jp.loc[pid, "b_first_div_idx"] if pid in jp.index else np.nan
            echo_rows.append({"prompt_id": pid,
                              "first_head_disagreement_commit": first_diff,
                              f"{b}_first_divergence_from_base": fd_b})
        et = pd.DataFrame(echo_rows)
        write_csv(et, outdir, "t3_top100_echo")
        print("top-100 echo cross: median first head-disagreement commit =",
              et["first_head_disagreement_commit"].median(),
              f"; median {b} first divergence-from-base =",
              et[f"{b}_first_divergence_from_base"].median())

    print(pd.DataFrame(rows).to_string(index=False))
    print("Observational stratification only — no causal claim. "
          "TIE_EPS caveat n/a here (token-id equality).")


if __name__ == "__main__":
    main()
