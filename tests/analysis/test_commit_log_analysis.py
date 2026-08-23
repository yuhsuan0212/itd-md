"""Unit tests for analysis/commit_log, pinned against the acceptance logs.

Pins (per the task's global rules):
  - telescoping closes exactly on the GPU acceptance logs;
  - the K-prefix property holds between the K=4 and K=8 observer ledgers;
  - dual-head self-consistency is bit-exact when the aux head IS the primary
    head (CPU fake backbone — no GPU needed);
  - B3 shortlist mass ≤ 1 on every commit, which is only true when the logged
    logsumexp is at the sampling temperature (the B0 fix): schema-v3 logs pass,
    v2 logs would fail loudly.

Usage: python tests/analysis/test_commit_log_analysis.py [accept_root]
  accept_root defaults to the newest output/_commit_log_accept/* containing
  ledgers (must be schema v3, i.e. produced after the B0 fix).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analysis.commit_log import b1_ledger, b2_floor, b3_mass, b4_escape, b5_gain, b6_ordinal, b7_link  # noqa: E402
from analysis.commit_log.loader import load_run  # noqa: E402


def newest_accept_root() -> Path:
    roots = sorted(
        p
        for p in (REPO / "output" / "_commit_log_accept").iterdir()
        if (p / "a2_redact_log" / "commit_log" / "manifest.json").exists()
    )
    assert roots, "no acceptance runs found"
    for root in reversed(roots):
        manifest = json.loads(
            (root / "a2_redact_log" / "commit_log" / "manifest.json").read_text()
        )
        if int(manifest.get("schema_version", -1)) >= 3:
            return root
    raise AssertionError("no schema-v3 acceptance run found — re-run commit_log_accept.sh")


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_accept_root()
    print(f"acceptance root: {root}")

    a2 = load_run(root / "a2_redact_log", name="a2_redact_k4")
    b2 = load_run(root / "b2_observe_k4", name="observer_k4")
    c1 = load_run(root / "c1_observe_k8", name="observer_k8")
    assert a2.K == 4 and b2.K == 4 and c1.K == 8
    assert a2.has_aux and not b2.has_aux
    print("loader + schema validation OK")

    out = Path(tempfile.mkdtemp(prefix="commit_log_analysis_test_"))

    # B1: telescoping closes exactly at 10-prompt scale
    for run in (a2, b2, c1):
        res = b1_ledger.analyze(run, out)
        assert res["telescope_error_max"] < 1e-5, (run.name, res["telescope_error_max"])
    print("B1 telescoping closes (max err < 1e-5) OK")

    # K-prefix property between the two observers (same trajectories)
    k4 = b2.commits.set_index(["prompt_id", "step", "abs_pos"])
    k8 = c1.commits.set_index(["prompt_id", "step", "abs_pos"])
    assert set(k4.index) == set(k8.index)
    for key in k4.index:
        assert list(k4.loc[key, "cand_token_ids"]) == list(k8.loc[key, "cand_token_ids"][:4]), key
    print(f"K-prefix property over {len(k4)} commits OK")

    # B2 on the K=8 observer: k=8 all-risky rate must be <= k=1 rate (nested)
    res2 = b2_floor.analyze(c1, out)
    floor = res2["floor"]
    strict = floor[floor["kind"] == "strict"].set_index("k")["value"]
    assert all(strict[k + 1] <= strict[k] + 1e-9 for k in range(1, 8)), strict
    print("B2 floor curve monotone in k OK")

    # B3: shortlist mass <= 1 everywhere — only true with the tau-scaled lse
    for run in (a2, b2, c1):
        frame = b3_mass.mass_frame(run)
        assert float(frame["shortlist_mass"].max()) <= 1.0 + 1e-4, run.name
        assert float(frame["delta"].min()) >= 0.0
        b3_mass.analyze(run, out)
    m4 = b3_mass.mass_frame(b2).set_index(["prompt_id", "step", "abs_pos"])["shortlist_mass"]
    m8 = b3_mass.mass_frame(c1).set_index(["prompt_id", "step", "abs_pos"])["shortlist_mass"]
    joined = m4.to_frame("m4").join(m8.to_frame("m8"))
    assert (joined["m8"] >= joined["m4"] - 1e-6).all(), "K=8 mass must dominate K=4"
    print("B3 mass sane (<=1, nested in K) — B0 lse semantics verified OK")

    # B4 escape frame on the K=8 observer
    esc = b4_escape.escape_frame(c1)
    assert (esc["gap44"] >= -1e-9).all()
    b4_escape.analyze(c1, None, out)
    print(f"B4 escape frame OK (escape rate {esc['escape'].mean():.3f})")

    # B5 paired decomposition: redact K4 vs observer K4 (same seeds -> same
    # fully-masked start; first-base must match bit-exactly)
    res5 = b5_gain.analyze(a2, b2, out)
    assert res5["first_base_mismatch_max"] < 1e-7, res5["first_base_mismatch_max"]
    got = {r["stat"]: r for _, r in res5["summary"].iterrows()}
    assert abs((got["direct"]["value"] + got["eps_term"]["value"] + got["D"]["value"]) - got["gain"]["value"]) < 1e-9
    print("B5 decomposition exact + paired starts bit-exact OK")

    # B6 dual-head on a2 (TI-polytope aux); synthetic faithfulness pairs
    res6 = b6_ordinal.analyze(a2, out)
    assert "dual" in res6
    pairs = [
        {"cheap": [0.0, 1.0, 2.0], "true_dr": [0.0, 1.0, 2.0], "rho_bin": 0},  # hit
        {"cheap": [2.0, 1.0, 0.0], "true_dr": [0.0, 1.0, 2.0], "rho_bin": 0},  # inversion
        {"cheap": [1.0, 0.0, 2.0], "true_dr": [0.0, 1.0, 2.0], "rho_bin": 0},  # regret 1.0
    ]
    pairs_path = out / "pairs.json"
    pairs_path.write_text(json.dumps(pairs))
    faith = b6_ordinal.analyze_faithfulness_pairs(pairs_path, out)
    vals = {r["stat"]: r["value"] for _, r in faith.iterrows()}
    assert abs(vals["argmin_hit_rate"] - 1 / 3) < 1e-9
    assert abs(vals["top1_inversion_rate"] - 1 / 3) < 1e-9
    assert abs(vals["realized_regret_mean"] - 1.0) < 1e-9
    print("B6 dual-head + synthetic faithfulness pins OK")

    # Dual-head bit-exact self-consistency: CPU fake backbone, aux == primary
    import torch
    from tests.cpu.test_commit_log_cpu import TinyLM, TinyPolytope, run as cpu_run
    from generate import AuxRiskHead
    from utils.commit_log import CommitLogWriter, read_log_table

    torch.manual_seed(0)
    model = TinyLM().eval()
    poly = TinyPolytope(thresh=0.0)
    with tempfile.TemporaryDirectory() as d:
        w = CommitLogWriter(d, rank=0, flush_every_prompts=1)
        w.begin_prompt(0, prompt_id=0, record_id=0)
        cpu_run(model, poly, temperature=0.3, commit_logger=w,
                aux=AuxRiskHead(head=poly, encoder=None))
        w.close()
        commits = read_log_table(d, "commits").to_pylist()
    for c in commits:
        assert c["aux_cand_delta_r"] == c["cand_delta_r"], "dual-head not bit-exact"
        assert c["aux_committed_delta_r"] == c["committed_delta_r"]
    print(f"dual-head self-consistency bit-exact over {len(commits)} commits OK")

    # F3 reconciliation variants: original (relative) must be a subset of the
    # absolute definition (base >= 0 implies min dR > 0 -> min(base+dR) > 0)
    from analysis.commit_log import f3_reconcile

    t = f3_reconcile.analyze(a2, out).set_index("variant")
    orig = t.loc["original: min dR > 0, active only"]
    absv = t.loc["absolute: min (base+dR) > 0, active"]
    assert orig["n_trap_commits"] <= absv["n_trap_commits"]
    assert t.loc["absolute, >= 0 (trivially all), active"]["frac_prompts_with_trap"] == 1.0
    print("F3 variant table consistent (relative subset of absolute) OK")

    # F2 severity: on the same-head dual log every disagreement is impossible
    # (identical dR arrays) -> zero rows; on a2 (TD vs TI) frame is well-formed
    from analysis.commit_log import b6_ordinal as b6m

    sev = b6m.disagreement_severity(a2)
    assert (sev["severity_primary"] >= -1e-9).all()
    assert set(sev.columns) >= {"severity_primary", "severity_aux", "functional"}
    b6m.analyze_severity(a2, out)
    print(f"F2 severity frame OK ({len(sev)} disagreements on acceptance a2)")

    # Task 4 distribution stats: decomposition restricted to active prompts
    # still satisfies the identity; frac_positive in [0,1]
    dist = res5["distribution"].set_index("stat")
    assert 0.0 <= dist.loc["D_frac_positive", "value"] <= 1.0
    ga = dist.loc["gain_active_prompts", "value"]
    da = dist.loc["direct_active_prompts", "value"]
    ea = dist.loc["eps_term_active_prompts", "value"]
    Da = dist.loc["D_active_prompts", "value"]
    assert abs(ga - (da + ea + Da)) < 1e-9
    print("Task-4 distribution stats identity on active prompts OK")

    # F1 keyed report: exercise the code path on the acceptance observers.
    # Observers commit BASE picks (never the argmin), so the REDACT-oriented
    # prediction legitimately token-mismatches at active commits — the real
    # leak-rate assertion belongs to the true keyed REDACT pair. Here we pin
    # what observers do guarantee: identical trajectories (no position
    # divergence) and a well-formed stats table.
    from analysis.commit_log import b4_escape as b4m

    kres = b4m.keyed_report(c1, b2, out)
    ks = kres["keyed_stats"].set_index("stat")
    assert ks.loc["position_divergence_rate", "value"] == 0.0
    assert set(kres["stopped_by"]) <= {
        "escape", "token_mismatch", "ambiguous", "ambiguous_tie_k4",
        "end", "position_divergence",
    }
    assert "terminal_risk_gap_k4_minus_k8" in ks.index
    print("F1 keyed-report path OK (observer pair: no position divergence)")

    # B7 link on a2 (isotonic monotone, spearman finite)
    res7 = b7_link.analyze_link(a2, out)
    assert np.isfinite(res7["spearman"])
    xs = np.loadtxt(out / f"b7_link_{a2.name}.csv", delimiter=",", skiprows=1)
    assert (np.diff(xs[:, 1]) >= -1e-12).all(), "isotonic fit not monotone"
    print("B7 isotonic link OK")

    # Manuscript macro lint: every \thNum* used by the paper is defined in the
    # generated macro file, and each usage line stays $-balanced after
    # expansion (math-context values must not nest $). Skipped when either
    # side is absent (fresh clone without .reference or without assets).
    import re

    macro_file = REPO / "paper_assets/theory/theory_numbers_paper.tex"
    tex_files = [
        REPO / ".reference/latex/ICLR/paper_iclr2027.tex",
        REPO / ".reference/latex/ICLR/supplementary_iclr2027.tex",
    ]
    if macro_file.exists() and all(t.exists() for t in tex_files):
        defs = dict(
            re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\} %", macro_file.read_text())
        )
        problems = []
        for tex in tex_files:
            for i, line in enumerate(tex.read_text().splitlines(), 1):
                used = re.findall(r"\\(thNum[A-Za-z]+)", line)
                if not used:
                    continue
                expanded = line
                for name in sorted(set(used), key=len, reverse=True):
                    if name not in defs:
                        problems.append(f"undefined \\{name} at {tex.name}:{i}")
                        continue
                    expanded = expanded.replace("\\" + name + "{}", defs[name])
                    expanded = expanded.replace("\\" + name, defs[name])
                if (expanded.count("$") - expanded.count("\\$")) % 2:
                    problems.append(f"unbalanced $ after expansion at {tex.name}:{i}")
        assert not problems, problems
        print(f"manuscript macro lint OK ({len(defs)} macros, {len(tex_files)} tex files)")
    else:
        print("manuscript macro lint skipped (paper or assets not present)")

    print("\nANALYSIS TESTS: all OK")


if __name__ == "__main__":
    main()
