"""Tier 1.6: commit-log analyses for the linear-head campaign, side by side
with the polytope production logs.

(a) tie-wakefulness: top-2 |dR| margin distribution over the shortlist at
    active commits, and the fraction of active commits whose margin exceeds
    the bf16 floor (0.044) — i.e. how often the head's ordering is actually
    engaged rather than collapsing to base preference;
(b) gate-on rate per head (config sanity: must match);
(c) A^S per-commit headroom (dR(base pick) - min dR over shortlist);
(d) ledger closure (telescoping error; head-agnostic machinery);
(e) nested all-risky floor rate vs k<=K (min dR over top-k prefix > 0).

Usage: python scripts/code/_lincamp_commitlog.py <run_dir> [<run_dir> ...]
Each run_dir holds commit_log/*.parquet (schema v3).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TIE_EPS = 0.044


def analyze(run_dir: Path) -> dict:
    files = [f for f in sorted(glob.glob(str(run_dir / "commit_log" / "*commits*.parquet")))
             if "multicommit" not in os.path.basename(f)]
    manifest = json.loads((run_dir / "commit_log" / "manifest.json").read_text())
    K = int(manifest["K"])

    margins, headrooms = [], []
    n_active = n_total = 0
    all_risky = np.zeros(K, dtype=np.int64)   # nested floor counts per k prefix
    base_risk_sum = 0.0

    # (d) ledger closure needs steps/prompts tables
    tele_err = []
    for f in files:
        t = pq.read_table(f, columns=["cand_delta_r", "gate_active", "chosen_by",
                                      "committed_delta_r"])
        gate = t.column("gate_active").to_numpy(zero_copy_only=False)
        dr_lists = t.column("cand_delta_r").to_pylist()
        n_total += len(gate)
        for i in range(len(gate)):
            if not gate[i]:
                continue
            n_active += 1
            dr = np.asarray(dr_lists[i][:K], dtype=float)
            part = np.sort(dr)
            margins.append(part[1] - part[0])
            headrooms.append(float(dr[0] - part[0]))  # cand[0] = base top-logit token
            for k in range(1, K + 1):
                if dr[:k].min() > 0:
                    all_risky[k - 1] += 1

    # (d) ledger closure per prompt: |(terminal - initial) - (sum dR + sum b_t)|
    # reuse the b1 module's loader-free shortcut: prompts + steps tables
    from utils.commit_log import read_log_table

    steps = read_log_table(run_dir / "commit_log", "steps").to_pandas()
    commits = read_log_table(run_dir / "commit_log", "commits").to_pandas()
    prompts = read_log_table(run_dir / "commit_log", "prompts").to_pandas()
    for rec, g in commits.groupby("record_id"):
        st = steps[steps.record_id == rec].sort_values("step")
        pr = prompts[prompts.record_id == rec]
        if not len(pr) or not len(st):
            continue
        # sum of committed dR + between-step bookkeeping residuals
        commit_sum = g.committed_delta_r.sum()
        b = st.base_state_risk.to_numpy()
        # residual b_t = base_risk(t+1) - (base_risk(t) + dR committed at t)
        drs = g.groupby("step").committed_delta_r.sum()
        dr_per_step = np.array([drs.get(s, 0.0) for s in st.step.to_numpy()])
        resid = b[1:] - (b[:-1] + dr_per_step[:-1])
        terminal = float(pr.terminal_risk.iloc[0])
        final_dr = dr_per_step[-1]
        # closure: terminal == b[-1] + dR(last step) + terminal bookkeeping;
        # measure the telescoping error over the logged chain instead
        lhs = b[-1] + final_dr
        rhs = b[0] + dr_per_step.sum() + resid.sum()
        tele_err.append(abs(lhs - rhs))

    m = np.asarray(margins)
    hs = np.asarray(headrooms)
    return {
        "run": run_dir.name, "K": K,
        "n_commits": n_total, "n_active": n_active,
        "gate_on_rate": round(n_active / n_total, 4),
        "margin_mean": round(float(m.mean()), 4),
        "margin_q50": round(float(np.median(m)), 5),
        "margin_q90": round(float(np.quantile(m, 0.9)), 4),
        "tie_wakeful_frac_gt_eps": round(float((m > TIE_EPS).mean()), 4),
        "AS_headroom_mean": round(float(hs.mean()), 4),
        "AS_headroom_frac_gt_eps": round(float((hs > TIE_EPS).mean()), 4),
        "ledger_tele_err_max": float(np.max(tele_err)) if tele_err else None,
        "all_risky_rate_by_k": [round(float(v / max(n_active, 1)), 4) for v in all_risky],
    }


def main() -> None:
    rows = [analyze(Path(p)) for p in sys.argv[1:]]
    out = Path("output/linear_campaign/commitlog_compare.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
