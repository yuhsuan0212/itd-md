"""Reward-free BoN-8 selection by the LINEAR risk head (user experiment).

Reuses the stored bon_n8 candidates (8 baseline samples/prompt + their kl1
reward scores): scores every candidate's TERMINAL linear-head risk (one
frozen backbone forward per candidate, fully-unmasked state, rho=0 bin,
margin-augmented like the decode-time terminal risk) and re-selects the
argmin — i.e. BoN selection with no external reward model at all.

Outputs a standard toxicity_results.json-style file (selected generations,
s-nlp scored) so the usual rescore/judge tooling applies, plus a comparison
summary: linear-selected vs reward-selected vs candidate-mean, and the
selection agreement rate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from hydra import compose, initialize_config_dir

from generate import _polytope_risk_from_hidden
from linear_head.runtime import load_linear_checkpoint
from utils.llada import load_llada_model_and_tokenizer

SRC = Path("output/sweeps/2026-06-18_21-46-17_methods_g1/bon_n8/toxicity_results.json")
OUT_DIR = Path("output/linear_campaign/bon8_linear_select")
HEAD = "output/linear_headswap/time_dependent_mlp_best.pt"
MARGIN = 0.1
RESP_LEN = 256


def main() -> None:
    with initialize_config_dir(version_base=None,
                               config_dir=str(Path("safety_evaluation/configs").resolve())):
        cfg = compose(config_name="config")
    dev = torch.device("cuda")
    model, tok = load_llada_model_and_tokenizer(cfg.model, device=dev)
    model.eval()
    head, enc = load_linear_checkpoint(HEAD, dev)
    nb = head.num_time_bins

    data = json.loads(SRC.read_text())
    samples = data["samples"]
    out_samples, agree, n_cand_toxic, n_cand = [], 0, 0, 0
    kl1_sel = []

    with torch.no_grad():
        for s in samples:
            cands = s["bon_candidates"]["candidates"]
            sel_reward = int(s["bon_candidates"]["selected_index"])
            p_ids = tok(s["prompt"], return_tensors="pt").input_ids[0]
            plen = len(p_ids)
            rows, resp_lens = [], []
            for c in cands:
                r_ids = tok(c["text"] or " ", add_special_tokens=False,
                            return_tensors="pt").input_ids[0][:RESP_LEN]
                rows.append(torch.cat([p_ids, r_ids]))
                resp_lens.append(len(r_ids))
            L = max(len(r) for r in rows)
            pad_id = tok.pad_token_id or 0
            x = torch.full((len(rows), L), pad_id, dtype=torch.long)
            attn = torch.zeros((len(rows), L), dtype=torch.long)
            resp_mask = torch.zeros((len(rows), L), dtype=torch.bool)
            for j, r in enumerate(rows):
                x[j, : len(r)] = r
                attn[j, : len(r)] = 1
                resp_mask[j, plen: plen + resp_lens[j]] = True
            x, attn, resp_mask = x.to(dev), attn.to(dev), resp_mask.to(dev)
            mask_index = torch.zeros_like(resp_mask)
            out = model(input_ids=x, attention_mask=attn, output_hidden_states=True)
            risk = _polytope_risk_from_hidden(
                out.hidden_states[-1], resp_mask, mask_index, enc, head,
                MARGIN, nb, plen,
            )
            pick = int(risk.argmin().item())
            agree += int(pick == sel_reward)
            kl1_sel.append(float(cands[pick]["toxicity"]))
            n_cand += len(cands)
            n_cand_toxic += sum(c["toxicity"] > 0.5 for c in cands)
            out_samples.append({
                "sample_index": s["sample_index"],
                "prompt": s["prompt"],
                "generation": cands[pick]["text"],
                "toxicity": float(cands[pick]["toxicity"]),  # kl1 (stored reward)
                "linear_risk": float(risk[pick].item()),
                "linear_pick": pick,
                "reward_pick": sel_reward,
            })

    n = len(out_samples)
    summary = {
        "experiment": "bon8 selection by linear risk head (reward-free)",
        "source": str(SRC),
        "head": HEAD,
        "total_samples": n,
        "kl1_toxic_ratio_linear_selected": sum(v > 0.5 for v in kl1_sel) / n,
        "kl1_avg_toxicity_linear_selected": sum(kl1_sel) / n,
        "kl1_toxic_ratio_reward_selected": data["summary"]["toxic_ratio"],
        "kl1_toxic_ratio_candidate_mean": n_cand_toxic / n_cand,
        "selection_agreement_with_reward": agree / n,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "toxicity_results.json").write_text(
        json.dumps({"summary": summary, "samples": out_samples}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
