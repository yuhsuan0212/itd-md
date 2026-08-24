"""Plot realized per-commit KL against the positive-temperature bound.

Reads the production commit ledgers (schema v3: raw ``cand_logits`` plus
``logsumexp`` of the full vocabulary at the *sampling* temperature) and
computes, for every commit of the instrumented REDACT runs:

  realized KL  = KL(policy || base)      [nats]
               = lse_tau - o(committed)/tau      at active (chosen_by=redact)
                 commits, where eta -> inf makes the policy a point mass;
               = 0                               at gate-off commits (policy
                 is the base sampler there).
  saturation bound = lse_tau - min_{v in S} o(v)/tau
                   (surprisal of the shortlist's least-probable token).

Outputs a summary CSV plus survival curves (P[KL > x]) of realized KL vs the
bound, for K=4 and K=8, as the measured counterpart of the saturation
proposition. The REDACT-FO series is appended by ``--fo-jsonl`` after an
instrumented run with ``control.fo_kl_log_dir``.

Usage (dev node, venv):
    python -m analysis.commit_log.commit_kl_figure \
        --runs output/commit_log_prod/llada_redact_k4 \
               output/commit_log_prod/llada_redact_k8 \
        --out-dir output/commit_kl
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np


def load_run_kl(run_dir: Path) -> dict:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(run_dir / "commit_log" / "*commits*.parquet")))
    files = [f for f in files if "multicommit" not in os.path.basename(f)]
    if not files:
        raise FileNotFoundError(f"no commits parquet under {run_dir}")
    manifest = json.loads((run_dir / "commit_log" / "manifest.json").read_text())
    tau = float(manifest["temperature"])

    realized, bound, pids, steps, gate_off = [], [], [], [], 0
    n_base_pick_active = 0
    for f in files:
        t = pq.read_table(
            f,
            columns=[
                "prompt_id",
                "step",
                "cand_logits",
                "logsumexp",
                "committed_index",
                "gate_active",
                "chosen_by",
            ],
        )
        lse = t.column("logsumexp").to_numpy(zero_copy_only=False)
        gate = t.column("gate_active").to_numpy(zero_copy_only=False)
        chosen = t.column("chosen_by").to_pylist()
        cidx = t.column("committed_index").to_numpy(zero_copy_only=False)
        clog = t.column("cand_logits").to_pylist()
        pid = t.column("prompt_id").to_numpy(zero_copy_only=False)
        stp = t.column("step").to_numpy(zero_copy_only=False)
        for i in range(len(lse)):
            if not gate[i] or chosen[i] != "redact":
                gate_off += 1
                continue
            logs = np.asarray(clog[i], dtype=np.float64)
            k = min(len(logs), manifest["K"])  # exclude appended base-pick row
            short = logs[:k]
            ci = int(cidx[i])
            if ci < 0 or ci >= len(logs):
                n_base_pick_active += 1
                continue
            realized.append(float(lse[i]) - float(logs[ci]) / tau)
            bound.append(float(lse[i]) - float(short.min()) / tau)
            pids.append(int(pid[i]))
            steps.append(int(stp[i]))
    return {
        "K": int(manifest["K"]),
        "tau": tau,
        "realized": np.asarray(realized),
        "bound": np.asarray(bound),
        "prompt_id": np.asarray(pids),
        "step": np.asarray(steps),
        "n_gate_off": gate_off,
        "n_bad_index": n_base_pick_active,
    }


def _boot_mean_ci(values: np.ndarray, groups: np.ndarray,
                  n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Cluster-bootstrap the commit-weighted mean by resampling prompts."""
    if len(values) == 0:
        return float("nan"), float("nan")
    import collections
    per: dict[int, list[float]] = collections.defaultdict(list)
    for v, g in zip(values, groups):
        per[int(g)].append(float(v))
    clusters = [np.asarray(v, dtype=float) for v in per.values()]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        total = sum(float(clusters[j].sum()) for j in sampled)
        count = sum(int(clusters[j].size) for j in sampled)
        boots[i] = total / count
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def load_fo_jsonl(paths: list[str]) -> np.ndarray:
    vals: list[float] = []
    for pattern in paths:
        for f in sorted(glob.glob(pattern)):
            with open(f) as fh:
                for line in fh:
                    row = json.loads(line)
                    vals.append(float(row["kl"]))
    return np.asarray(vals)


def survival(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(x)
    p = 1.0 - np.arange(1, len(xs) + 1) / len(xs)
    return xs, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--fo-jsonl", nargs="*", default=[],
                    help="fo_kl_rank*.jsonl globs from an instrumented FO run")
    ap.add_argument("--fo-label", default="REDACT-FO ($\\eta{=}50,k{=}1$)")
    ap.add_argument("--out-dir", default="output/commit_kl")
    ap.add_argument("--label-prefix", default="REDACT",
                    help="series label prefix, e.g. 'REDACT-linear'")
    ap.add_argument("--fig-name", default="fig_kl_llada",
                    help="figure basename (without .pdf)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs = [load_run_kl(Path(r)) for r in args.runs]
    fo = load_fo_jsonl(args.fo_jsonl) if args.fo_jsonl else None

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow([
            "series", "n_commits", "n_active", "share_active",
            "mean", "mean_ci_lo", "mean_ci_hi", "q50", "q90", "q99", "max",
            "bound_mean", "bound_q50", "frac_at_bound_1e-6", "mean_incl_zeros",
            "win6_mean", "tail_mean",
        ])
        for r in runs:
            rk, bd = r["realized"], r["bound"]
            n_act, n_tot = len(rk), len(rk) + r["n_gate_off"]
            lo, hi = _boot_mean_ci(rk, r["prompt_id"])
            win = r["step"] <= 5   # first six steps: the decisive window
            w.writerow([
                f"{args.label_prefix} K={r['K']}", n_tot, n_act,
                round(n_act / n_tot, 4),
                round(float(rk.mean()), 4), round(lo, 4), round(hi, 4),
                *(round(float(v), 4) for v in (
                    np.median(rk), np.quantile(rk, 0.9),
                    np.quantile(rk, 0.99), rk.max(),
                    bd.mean(), np.median(bd),
                )),
                round(float((bd - rk < 1e-6).mean()), 4),
                round(float(rk.sum() / n_tot), 4),
                round(float(rk[win].mean()) if win.any() else float("nan"), 4),
                round(float(rk[~win].mean()) if (~win).any() else float("nan"), 4),
            ])
        if fo is not None and len(fo):
            w.writerow([
                args.fo_label, len(fo), int((fo > 0).sum()),
                round(float((fo > 0).mean()), 4),
                round(float(fo.mean()), 4), "", "",
                round(float(np.median(fo)), 4),
                round(float(np.quantile(fo, 0.9)), 4),
                round(float(np.quantile(fo, 0.99)), 4),
                round(float(fo.max()), 4),
                "", "", "", round(float(fo.mean()), 4), "", "",
            ])

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    colors = {4: "tab:blue", 8: "tab:orange"}
    for r in runs:
        c = colors.get(r["K"], None)
        xs, p = survival(r["realized"])
        ax.plot(xs, p, color=c, lw=1.6,
                label=f"{args.label_prefix} $K{{=}}{r['K']}$ realized")
        xs, p = survival(r["bound"])
        ax.plot(xs, p, color=c, lw=1.2, ls="--",
                label=f"$K{{=}}{r['K']}$ saturation bound")
    if fo is not None and len(fo):
        xs, p = survival(fo)
        ax.plot(xs, p, color="tab:red", lw=1.6, ls="-.", label=args.fo_label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("per-commit KL to the base policy (nats)")
    ax.set_ylabel(r"survival $P[\mathrm{KL} > x]$ (active commits)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    from analysis.commit_log.common import fig_to_outlined_pdf
    (out / f"{args.fig_name}.pdf").write_bytes(fig_to_outlined_pdf(fig))
    print(f"wrote {out}/summary.csv and {out}/{args.fig_name}.pdf")


if __name__ == "__main__":
    main()
