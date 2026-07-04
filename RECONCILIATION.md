# Reconciliation: the published all-risky ("trapped commit") statistics

**Paper claims** (Results ¶saturation; Limitations (ii)): *"the floor where all
top-K candidates are risky (75.3% of prompts hit it, 5.1 times on average)"* /
*"(75.3% of prompts, 5.1 times each)"*.

## What the original counter measured

The numbers came from the `forced_risky=` field of the `[grad-ctrl]` log line,
added in commit `4e4a9b1` (removed later with the deferral knob). Verbatim
definition:

```python
delta_r  = R_v - exact_base_risk[j]        # margin-augmented risk (γ = 0.1)
all_risky = float(delta_r.min().item()) > 0.0   # strict >, threshold 0.0
# counted inside the gate-active re-pick loop only
```

That is the **relative** condition — *every top-K candidate raises risk* —
under the **margin-augmented** risk, **strict >**, at **gate-active commits**.
Per `.reference/experiments.md:354`, the published values were read off an
**eta=1e7** run, not the eta=1e8 sweep row they are cited next to.

## Recomputation (instrumented K=4 production ledger, eta=1e8, n=8,622)

`analysis/commit_log/f3_reconcile.py` → `output/commit_log_analysis/f3_allrisky_variants_redact_k4.csv` (job 164165):

| definition variant | frac prompts ≥1 trap | mean among trapped | mean over ALL prompts |
|---|---|---|---|
| **original: min ΔR > 0, active only** | **0.750** | **6.76** | **5.06** |
| original, all commits | 0.768 | 6.72 | 5.16 |
| original, ≥ 0 (ties count) | 1.000 | 245.5 | 245.5 |
| original with bf16 tie guard (> 0.044) | 0.477 | 3.74 | 1.78 |
| absolute (task-spec): min(base+ΔR) > 0, active | 0.843 | 13.53 | 11.41 |
| absolute, all commits | 0.927 | 13.18 | 12.22 |
| absolute with tie guard | 0.656 | 8.42 | 5.53 |

## Findings

1. **The definition and 75.3% reproduce.** The original (relative, gate-active,
   strict) definition gives **75.0%** on the eta=1e8 ledger vs the published
   75.3% (measured at eta=1e7) — consistent to within the eta difference.
2. **The "5.1" is the ALL-PROMPT mean, not the among-trapped mean.** The
   counter's per-prompt average over *all* prompts is **5.06** (≈ published
   5.1); the mean *among prompts that hit the floor* is **6.76**. The paper's
   phrasings — "5.1 times on average" and especially Limitations (ii)'s
   "5.1 times each" — read as the among-trapped mean, which is wrong by ~33%.
3. Definition sensitivity, for the record: the task-spec absolute condition
   (outside the γ-shrunk safe set) gives 84.3% / 13.5; adding the bf16 tie
   guard to the original definition gives 47.7% / 3.7. The `≥ 0` variant is
   degenerate (ΔR = 0 ties are ubiquitous in safe states) and can be ruled
   out as what the counter measured.

## What the paper should cite

Cite from the auditable instrumented ledger (same seeds/config as the
published K=4 η→∞ row), keeping the original relative definition:

> the floor where every top-K candidate raises risk (**75.0%** of prompts hit
> it; **5.1** trapped commits per prompt on average, **6.8** among the prompts
> that hit it)

- Results ¶saturation: replace "75.3% … 5.1 times on average" with the above
  (or keep 5.1 but disambiguate "per prompt on average, over all prompts").
- **Limitations (ii) needs the correction**: "75.3% of prompts, 5.1 times
  each" → "75.0% of prompts, 6.8 times each" (or rephrase to the all-prompt
  mean). "Each" with 5.1 is not supported under any variant.
- Optionally footnote that under the measured bf16 noise floor (ties ≤ 0.044
  not counted) the trap rate drops to 47.7% / 3.7 — the floor estimate is
  noise-sensitive at the margins.

Macros `\thTrapPromptFracOriginal` / `\thTrapMeanCountOriginal` in
`paper_assets/theory/theory_numbers.tex` carry the ledger values.
