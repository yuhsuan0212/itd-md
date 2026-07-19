"""Tier 0b reporter: side-by-side decision audit of the two heads' own
first-order scores vs their own exact ΔR, on identical audit states.
Reuses analysis.commit_log.b6_ordinal.analyze_faithfulness_pairs verbatim."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.commit_log.b6_ordinal import analyze_faithfulness_pairs

OUT = Path("output/linear_campaign")
for name in ("polytope", "linear"):
    p = OUT / f"faith_pairs_{name}.json"
    df = analyze_faithfulness_pairs(p, OUT / f"b6_faith_{name}")
    if df is None:
        print(f"{name}: pairs file missing"); continue
    print(f"== {name} ==")
    print(df.to_string(index=False))
