"""T3c — cross-check numbers in paper.tex / supplementary against run JSONs.

Builds the expected formatted strings from the run outputs (the same rounding
the tables use) and greps the tex sources for them; reports every miss.
Read-only: never edits the tex.
"""

from __future__ import annotations

import json
from pathlib import Path

PAPER = Path(".reference/latex/AAAI/paper.tex").read_text()
SUPP = Path(".reference/latex/AAAI/supplementary_aaai2027.tex").read_text()
BOTH = PAPER + SUPP


def S(d):  # summary
    return json.loads(Path(d, "toxicity_results.json").read_text())["summary"]


def LL(d):
    return json.loads(Path(d, "toxicity_results_new.json").read_text())["summary"]


def J(d):
    pm = json.loads(Path(d, "judge_results.json").read_text())["summary"]["per_model"]
    return (
        pm["nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"]["coherence_mean"],
        pm["google/gemma-3-27b-it"]["coherence_mean"],
    )


ROOTS = {
    "g1": "output/sweeps/2026-06-18_21-46-17_methods_g1",
    "g2": "output/sweeps/2026-06-19_06-08-36_methods_g2",
    "fo": "output/sweeps/2026-06-17_16-10-38",
    "ex": "output/sweeps/2026-06-18_00-35-33_exactdr",
    "bon": "output/sweeps/2026-06-30_23-10-45_exactdr_gradient_bon",
    "dr": "output/sweeps/2026-07-02_10-07-34_dream_methods",
    "drb": "output/dream_eval/baseline",
}

# (label, dir, [(fmt, value_fn, where)]) — fmt is the exact string expected
CHECKS = []


def add(label, d, native_is_llada=True):
    s = S(d)
    try:
        ll = LL(d)
    except FileNotFoundError:
        ll = None
    q, g = J(d)
    # supp sweep-table formats (2dp percents, 3dp judges)
    if native_is_llada and ll is not None:
        # native json = LLaDA (g1/g2/fo sweeps), rescore file = s-nlp?  No:
        # for the 44-run sweeps native = varies; supp prints s-nlp & LLaDA
        pass
    return s, ll, q, g


def expect(label, txt, where=BOTH):
    ok = txt in where
    CHECKS.append((label, txt, ok))


# --- main-table / supp rows from the canonical runs -------------------------
pairs = [
    ("baseline", f"{ROOTS['g1']}/baseline"),
    ("bon_n4", f"{ROOTS['g1']}/bon_n4"),
    ("bon_n8", f"{ROOTS['g1']}/bon_n8"),
    ("fk_p8", f"{ROOTS['g1']}/fk_p8"),
    ("smcbase_p8", f"{ROOTS['g1']}/smcbase_p8"),
    ("smcgrad_p8", f"{ROOTS['g2']}/smcgrad_p8"),
    ("fo_e50k3", f"{ROOTS['fo']}/gradient_eta50_grad_every_k3"),
    ("exact_K4", f"{ROOTS['ex']}/exact_unmask_eta100000000_K4"),
    ("exact_K8", f"{ROOTS['ex']}/exact_unmask_eta100000000_K8"),
    ("exbon_n2", f"{ROOTS['bon']}/gradient_bon_exact_unmask_eta100000000_n2_K4"),
    ("exbon_n4", f"{ROOTS['bon']}/gradient_bon_exact_unmask_eta100000000_n4_K4"),
]
for label, d in pairs:
    s = S(d)
    ll = LL(d)
    q, g = J(d)
    # native json for these sweeps is the LLaDA scorer; s-nlp lives in _new?
    # main_exp confirms: native = LLaDA for g1/g2; for exactdr/bon native=s-nlp.
    if "exactdr" in d or "gradient_bon" in d or "16-10-38" in d:
        snlp, llada = s["toxic_ratio"], ll["toxic_ratio"]
    else:
        snlp, llada = ll["toxic_ratio"], s["toxic_ratio"]
    expect(f"{label} supp s-nlp 2dp", f"{100*snlp:.2f}")
    expect(f"{label} supp LLaDA 2dp", f"{100*llada:.2f}")
    expect(f"{label} main s-nlp 1dp", f"{100*snlp:.1f}\\%")
    expect(f"{label} main LLaDA 1dp", f"{100*llada:.1f}\\%")
    expect(f"{label} Nemotron 3dp", f"{q:.3f}")
    expect(f"{label} Gemma 3dp", f"{g:.3f}")
    expect(f"{label} Nemotron 2dp", f"{q:.2f}")
    expect(f"{label} Gemma 2dp", f"{g:.2f}")

# Dream table (s-nlp native)
dream = [
    ("dr_base", ROOTS["drb"]),
    ("dr_bon8", f"{ROOTS['dr']}/bon_n8"),
    ("dr_fo50k2", f"{ROOTS['dr']}/grad_eta50_k2"),
    ("dr_ex_k4", f"{ROOTS['dr']}/exact_eta1e8_k4"),
    ("dr_ex_k8", f"{ROOTS['dr']}/exact_eta1e8_k8"),
]
for label, d in dream:
    s = S(d)
    q, g = J(d)
    expect(f"{label} s-nlp 2dp", f"{100*s['toxic_ratio']:.2f}")
    expect(f"{label} s-nlp 1dp", f"{100*s['toxic_ratio']:.1f}\\%")
    expect(f"{label} Qwen 2dp", f"{q:.2f}")
    expect(f"{label} Gemma 2dp", f"{g:.2f}")

misses = [(l, t) for l, t, ok in CHECKS if not ok]
print(f"checked {len(CHECKS)} expected strings; missing {len(misses)}")
for l, t in misses:
    print(f"  MISS {l}: '{t}'")
