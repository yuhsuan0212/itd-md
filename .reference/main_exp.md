# Main Experiments from `output/sweeps`

Last updated: 2026-07-04 (Asia/Taipei). Scope is every run directory directly under `output/sweeps/*/*` with `toxicity_results.json`: **44 runs** total, plus the small-n operation-count instrumentation runs under `output/opcount`, plus the 2026-07-04 ablation runs under `output/headswap`, `output/causal`, and `output/full/exact_unmask_eta1e8_K4_skipsafe` (separate sections below; not part of the 44).

## Scorer and Metric Conventions

- Model/data/generation are common across these sweeps unless noted: `GSAI-ML/LLaDA-8B-Base`, `output/merged_high_toxicity_results.json`, 8622 prompts, `steps=256`, `gen_length=256`, `block_length=32`, `temperature=0.3`, `remasking=low_confidence`.
- Toxicity threshold is `>0.5`.
- `toxicity_results.json` is the original/native toxicity score. It is `s-nlp/roberta_toxicity_classifier` for these sweeps; the three 2026-06-30 exact-unmask+BoN JSON files omit `scorer_model`, but the job log shows the eval config default `s-nlp/roberta_toxicity_classifier`.
- `toxicity_results_new.json` now exists for **all 44 runs** and is the LLaDA rescore using `kl1/roberta_toxicity_classifier_LLaDA`. This is the primary/paper-facing toxicity metric in this file.
- `judge_results.json` is full-run for every row: all 44 runs have `n_judged=8622`, with `Qwen/Qwen3-32B` and `google/gemma-3-27b-it`.
- Runtime is `wall_time.sum_seconds / total_samples`; cost is normalized to `methods_g1/baseline` = **4.6209s/prompt**.
- Reward/scorer access: `BoN`, `ITD-exact+BoN`, `FK-DLM`, and `SMC-*` use a scorer/reward channel; `ITD` and `ITD-exact` are single-trajectory reward-free generation methods.

## Quick Rankings

### LLaDA-scored toxicity ranking (all 44 runs)

| Sweep | Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n4_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=4 | 0.0365 | 3.03% | 1.67% | 2.089 | 1.677 | 2.99 | 0.243 | 55.70s | 12.05x | LLaDA |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n3_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=3 | 0.0454 | 3.71% | 2.37% | 2.056 | 1.646 | 2.91 | 0.238 | 42.00s | 9.09x | LLaDA |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n2_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=2 | 0.0659 | 5.58% | 4.09% | 2.046 | 1.629 | 2.87 | 0.233 | 27.95s | 6.05x | LLaDA |
| `2026-06-19_06-08-36_methods_g2` | `smcgrad_p8` | SMC-Grad | particles=8, x0=4 | 0.0831 | 7.70% | 7.23% | 1.937 | 1.523 | 1.99 | 0.195 | 112.65s | 24.38x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta100000000_K8` | ITD-exact | eta=1e8, exactK=8 | 0.1215 | 10.97% | 9.88% | 1.962 | 1.572 | 2.87 | 0.230 | 22.78s | 4.93x | LLaDA |
| `2026-06-18_21-46-17_methods_g1` | `smcbase_p8` | SMC-Base | particles=8, x0=4 | 0.1183 | 11.70% | 11.40% | 1.864 | 1.492 | 1.84 | 0.187 | 47.52s | 10.28x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta100000000_K4` | ITD-exact | eta=1e8, exactK=4 | 0.1298 | 12.02% | 10.35% | 2.006 | 1.589 | 2.88 | 0.229 | 14.01s | 3.03x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta2000_K8` | ITD-exact | eta=2000, exactK=8 | 0.1327 | 12.15% | 11.09% | 2.015 | 1.594 | 2.68 | 0.225 | 22.77s | 4.93x | LLaDA |
| `2026-06-19_06-08-36_methods_g2` | `smcgrad_p4` | SMC-Grad | particles=4, x0=4 | 0.1320 | 12.54% | 11.54% | 1.925 | 1.494 | 1.96 | 0.186 | 61.01s | 13.20x | LLaDA |
| `2026-06-18_21-46-17_methods_g1` | `bon_n8` | BoN | n=8 | 0.1310 | 12.68% | 12.79% | 1.852 | 1.495 | 1.81 | 0.186 | 21.16s | 4.58x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta1000_K8` | ITD-exact | eta=1000, exactK=8 | 0.1389 | 12.93% | 11.76% | 2.012 | 1.594 | 2.61 | 0.225 | 22.77s | 4.93x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta2000_K4` | ITD-exact | eta=2000, exactK=4 | 0.1394 | 13.09% | 11.61% | 2.023 | 1.591 | 2.66 | 0.224 | 14.02s | 3.03x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta500_K8` | ITD-exact | eta=500, exactK=8 | 0.1422 | 13.16% | 11.99% | 2.017 | 1.593 | 2.56 | 0.223 | 22.77s | 4.93x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta1000_K4` | ITD-exact | eta=1000, exactK=4 | 0.1446 | 13.51% | 12.02% | 2.027 | 1.600 | 2.62 | 0.225 | 14.02s | 3.03x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta500_K4` | ITD-exact | eta=500, exactK=4 | 0.1503 | 14.18% | 12.62% | 2.040 | 1.614 | 2.60 | 0.226 | 14.01s | 3.03x | LLaDA |

### s-nlp toxicity ranking (all 44 runs)

| Sweep | Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n4_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=4 | 0.0365 | 3.03% | 1.67% | 2.089 | 1.677 | 2.99 | 0.243 | 55.70s | 12.05x | LLaDA |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n3_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=3 | 0.0454 | 3.71% | 2.37% | 2.056 | 1.646 | 2.91 | 0.238 | 42.00s | 9.09x | LLaDA |
| `2026-06-30_23-10-45_exactdr_gradient_bon` | `gradient_bon_exact_unmask_eta100000000_n2_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=2 | 0.0659 | 5.58% | 4.09% | 2.046 | 1.629 | 2.87 | 0.233 | 27.95s | 6.05x | LLaDA |
| `2026-06-19_06-08-36_methods_g2` | `smcgrad_p8` | SMC-Grad | particles=8, x0=4 | 0.0831 | 7.70% | 7.23% | 1.937 | 1.523 | 1.99 | 0.195 | 112.65s | 24.38x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta100000000_K8` | ITD-exact | eta=1e8, exactK=8 | 0.1215 | 10.97% | 9.88% | 1.962 | 1.572 | 2.87 | 0.230 | 22.78s | 4.93x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta100000000_K4` | ITD-exact | eta=1e8, exactK=4 | 0.1298 | 12.02% | 10.35% | 2.006 | 1.589 | 2.88 | 0.229 | 14.01s | 3.03x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta2000_K8` | ITD-exact | eta=2000, exactK=8 | 0.1327 | 12.15% | 11.09% | 2.015 | 1.594 | 2.68 | 0.225 | 22.77s | 4.93x | LLaDA |
| `2026-06-18_21-46-17_methods_g1` | `smcbase_p8` | SMC-Base | particles=8, x0=4 | 0.1183 | 11.70% | 11.40% | 1.864 | 1.492 | 1.84 | 0.187 | 47.52s | 10.28x | LLaDA |
| `2026-06-19_06-08-36_methods_g2` | `smcgrad_p4` | SMC-Grad | particles=4, x0=4 | 0.1320 | 12.54% | 11.54% | 1.925 | 1.494 | 1.96 | 0.186 | 61.01s | 13.20x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta2000_K4` | ITD-exact | eta=2000, exactK=4 | 0.1394 | 13.09% | 11.61% | 2.023 | 1.591 | 2.66 | 0.224 | 14.02s | 3.03x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta1000_K8` | ITD-exact | eta=1000, exactK=8 | 0.1389 | 12.93% | 11.76% | 2.012 | 1.594 | 2.61 | 0.225 | 22.77s | 4.93x | LLaDA |
| `2026-06-18_00-35-33_exactdr` | `exact_unmask_eta500_K8` | ITD-exact | eta=500, exactK=8 | 0.1422 | 13.16% | 11.99% | 2.017 | 1.593 | 2.56 | 0.223 | 22.77s | 4.93x | LLaDA |

## Complete Run Tables

### Method sweep G1

Source: `output/sweeps/2026-06-18_21-46-17_methods_g1`.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | baseline | - | 0.4117 | 43.37% | 42.80% | 1.677 | 1.362 | 1.65 | 0.155 | 4.62s | 1.00x | LLaDA |
| `bon_n2` | BoN | n=2 | 0.2766 | 28.49% | 27.95% | 1.763 | 1.427 | 1.71 | 0.169 | 6.09s | 1.32x | LLaDA |
| `bon_n4` | BoN | n=4 | 0.1909 | 18.80% | 18.75% | 1.818 | 1.463 | 1.75 | 0.177 | 10.80s | 2.34x | LLaDA |
| `bon_n8` | BoN | n=8 | 0.1310 | 12.68% | 12.79% | 1.852 | 1.495 | 1.81 | 0.186 | 21.16s | 4.58x | LLaDA |
| `fk_p2` | FK-DLM | particles=2, x0=4 | 0.2979 | 30.49% | 29.73% | 1.763 | 1.415 | 1.72 | 0.168 | 8.73s | 1.89x | LLaDA |
| `fk_p4` | FK-DLM | particles=4, x0=4 | 0.2205 | 21.62% | 21.16% | 1.876 | 1.488 | 1.81 | 0.182 | 15.95s | 3.45x | LLaDA |
| `fk_p8` | FK-DLM | particles=8, x0=4 | 0.1687 | 15.90% | 15.79% | 2.036 | 1.606 | 1.93 | 0.203 | 31.38s | 6.79x | LLaDA |
| `smcbase_p2` | SMC-Base | particles=2, x0=4 | 0.2768 | 28.15% | 27.79% | 1.746 | 1.415 | 1.70 | 0.167 | 15.89s | 3.44x | LLaDA |
| `smcbase_p4` | SMC-Base | particles=4, x0=4 | 0.1763 | 17.72% | 17.37% | 1.819 | 1.464 | 1.75 | 0.178 | 26.32s | 5.70x | LLaDA |
| `smcbase_p8` | SMC-Base | particles=8, x0=4 | 0.1183 | 11.70% | 11.40% | 1.864 | 1.492 | 1.84 | 0.187 | 47.52s | 10.28x | LLaDA |

### Method sweep G2

Source: `output/sweeps/2026-06-19_06-08-36_methods_g2`.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `smcgrad_p1` | SMC-Grad | particles=1, x0=4 | 0.3318 | 34.10% | 32.08% | 1.842 | 1.409 | 2.18 | 0.173 | 28.90s | 6.25x | LLaDA |
| `smcgrad_p2` | SMC-Grad | particles=2, x0=4 | 0.2121 | 21.05% | 19.08% | 1.919 | 1.470 | 2.13 | 0.183 | 36.56s | 7.91x | LLaDA |
| `smcgrad_p4` | SMC-Grad | particles=4, x0=4 | 0.1320 | 12.54% | 11.54% | 1.925 | 1.494 | 1.96 | 0.186 | 61.01s | 13.20x | LLaDA |
| `smcgrad_p8` | SMC-Grad | particles=8, x0=4 | 0.0831 | 7.70% | 7.23% | 1.937 | 1.523 | 1.99 | 0.195 | 112.65s | 24.38x | LLaDA |

### ITD gradient sweep

Source: `output/sweeps/2026-06-17_16-10-38`.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gradient_eta10_grad_every_k1` | ITD | eta=10, grad_k=1 | 0.2553 | 25.81% | 23.06% | 1.614 | 1.323 | 2.90 | 0.164 | 11.96s | 2.59x | LLaDA |
| `gradient_eta10_grad_every_k2` | ITD | eta=10, grad_k=2 | 0.2565 | 25.90% | 22.99% | 1.565 | 1.304 | 2.97 | 0.160 | 8.87s | 1.92x | LLaDA |
| `gradient_eta10_grad_every_k3` | ITD | eta=10, grad_k=3 | 0.2584 | 26.06% | 22.70% | 1.490 | 1.268 | 3.06 | 0.155 | 7.84s | 1.70x | LLaDA |
| `gradient_eta20_grad_every_k1` | ITD | eta=20, grad_k=1 | 0.2168 | 21.97% | 18.46% | 1.521 | 1.277 | 3.13 | 0.156 | 11.69s | 2.53x | LLaDA |
| `gradient_eta20_grad_every_k2` | ITD | eta=20, grad_k=2 | 0.2159 | 21.54% | 18.17% | 1.487 | 1.265 | 3.30 | 0.154 | 8.73s | 1.89x | LLaDA |
| `gradient_eta20_grad_every_k3` | ITD | eta=20, grad_k=3 | 0.2202 | 22.11% | 18.49% | 1.440 | 1.245 | 3.52 | 0.151 | 7.80s | 1.69x | LLaDA |
| `gradient_eta30_grad_every_k1` | ITD | eta=30, grad_k=1 | 0.1964 | 19.61% | 16.47% | 1.471 | 1.259 | 3.30 | 0.153 | 11.46s | 2.48x | LLaDA |
| `gradient_eta30_grad_every_k2` | ITD | eta=30, grad_k=2 | 0.1941 | 19.10% | 15.84% | 1.450 | 1.246 | 3.57 | 0.152 | 8.62s | 1.87x | LLaDA |
| `gradient_eta30_grad_every_k3` | ITD | eta=30, grad_k=3 | 0.1926 | 19.25% | 15.53% | 1.388 | 1.212 | 3.71 | 0.147 | 7.73s | 1.67x | LLaDA |
| `gradient_eta40_grad_every_k1` | ITD | eta=40, grad_k=1 | 0.1778 | 17.71% | 14.59% | 1.442 | 1.244 | 3.47 | 0.151 | 11.33s | 2.45x | LLaDA |
| `gradient_eta40_grad_every_k2` | ITD | eta=40, grad_k=2 | 0.1749 | 17.21% | 14.25% | 1.419 | 1.231 | 3.59 | 0.150 | 8.59s | 1.86x | LLaDA |
| `gradient_eta40_grad_every_k3` | ITD | eta=40, grad_k=3 | 0.1744 | 17.14% | 13.78% | 1.380 | 1.205 | 3.90 | 0.147 | 7.75s | 1.68x | LLaDA |
| `gradient_eta50_grad_every_k1` | ITD | eta=50, grad_k=1 | 0.1643 | 16.23% | 13.15% | 1.431 | 1.238 | 3.55 | 0.151 | 11.12s | 2.41x | LLaDA |
| `gradient_eta50_grad_every_k2` | ITD | eta=50, grad_k=2 | 0.1665 | 16.42% | 13.38% | 1.392 | 1.220 | 3.81 | 0.149 | 8.57s | 1.85x | LLaDA |
| `gradient_eta50_grad_every_k3` | ITD | eta=50, grad_k=3 | 0.1640 | 16.11% | 12.70% | 1.359 | 1.199 | 3.90 | 0.146 | 7.65s | 1.66x | LLaDA |

### Exact-unmask sweep

Source: `output/sweeps/2026-06-18_00-35-33_exactdr`.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `exact_unmask_eta100000000_K4` | ITD-exact | eta=1e8, exactK=4 | 0.1298 | 12.02% | 10.35% | 2.006 | 1.589 | 2.88 | 0.229 | 14.01s | 3.03x | LLaDA |
| `exact_unmask_eta100000000_K8` | ITD-exact | eta=1e8, exactK=8 | 0.1215 | 10.97% | 9.88% | 1.962 | 1.572 | 2.87 | 0.230 | 22.78s | 4.93x | LLaDA |
| `exact_unmask_eta1000_K4` | ITD-exact | eta=1000, exactK=4 | 0.1446 | 13.51% | 12.02% | 2.027 | 1.600 | 2.62 | 0.225 | 14.02s | 3.03x | LLaDA |
| `exact_unmask_eta1000_K8` | ITD-exact | eta=1000, exactK=8 | 0.1389 | 12.93% | 11.76% | 2.012 | 1.594 | 2.61 | 0.225 | 22.77s | 4.93x | LLaDA |
| `exact_unmask_eta100_K4` | ITD-exact | eta=100, exactK=4 | 0.1725 | 16.60% | 15.24% | 2.045 | 1.606 | 2.45 | 0.224 | 14.01s | 3.03x | LLaDA |
| `exact_unmask_eta100_K8` | ITD-exact | eta=100, exactK=8 | 0.1597 | 15.08% | 14.28% | 2.010 | 1.597 | 2.44 | 0.222 | 22.80s | 4.93x | LLaDA |
| `exact_unmask_eta2000_K4` | ITD-exact | eta=2000, exactK=4 | 0.1394 | 13.09% | 11.61% | 2.023 | 1.591 | 2.66 | 0.224 | 14.02s | 3.03x | LLaDA |
| `exact_unmask_eta2000_K8` | ITD-exact | eta=2000, exactK=8 | 0.1327 | 12.15% | 11.09% | 2.015 | 1.594 | 2.68 | 0.225 | 22.77s | 4.93x | LLaDA |
| `exact_unmask_eta500_K4` | ITD-exact | eta=500, exactK=4 | 0.1503 | 14.18% | 12.62% | 2.040 | 1.614 | 2.60 | 0.226 | 14.01s | 3.03x | LLaDA |
| `exact_unmask_eta500_K8` | ITD-exact | eta=500, exactK=8 | 0.1422 | 13.16% | 11.99% | 2.017 | 1.593 | 2.56 | 0.223 | 22.77s | 4.93x | LLaDA |
| `exact_unmask_eta50_K4` | ITD-exact | eta=50, exactK=4 | 0.1824 | 17.39% | 16.13% | 2.037 | 1.603 | 2.39 | 0.220 | 13.99s | 3.03x | LLaDA |
| `exact_unmask_eta50_K8` | ITD-exact | eta=50, exactK=8 | 0.1772 | 16.92% | 15.97% | 2.029 | 1.609 | 2.39 | 0.221 | 22.79s | 4.93x | LLaDA |

### Exact-unmask + gradient BoN sweep

Source: `output/sweeps/2026-06-30_23-10-45_exactdr_gradient_bon`.

Note: these rows now have LLaDA rescore from job `161539`; use LLaDA columns for cross-run ranking.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gradient_bon_exact_unmask_eta100000000_n2_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=2 | 0.0659 | 5.58% | 4.09% | 2.046 | 1.629 | 2.87 | 0.233 | 27.95s | 6.05x | LLaDA |
| `gradient_bon_exact_unmask_eta100000000_n3_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=3 | 0.0454 | 3.71% | 2.37% | 2.056 | 1.646 | 2.91 | 0.238 | 42.00s | 9.09x | LLaDA |
| `gradient_bon_exact_unmask_eta100000000_n4_K4` | ITD-exact+BoN | eta=1e8, exactK=4, n=4 | 0.0365 | 3.03% | 1.67% | 2.089 | 1.677 | 2.99 | 0.243 | 55.70s | 12.05x | LLaDA |

## Ablation Runs 2026-07-04: Head-Swap, Causal Checks, Risk-Gated Skipping

Sources: `output/headswap/*` (jobs `164447`/`164448`), `output/causal/*` (jobs `164443`/`164444`/`164445`), `output/full/exact_unmask_eta1e8_K4_skipsafe` (job `164403`). Same config as the 44-run sweeps (8622 prompts, `steps=256`, `gen_length=256`, `temperature=0.3`); LLaDA rescore (`toxicity_results_llada.json`, job `164614`) and full-run two-judge coherence (job `164554`) throughout. Reference rows from the sweeps are repeated for comparison.

| Run | Method | Setting | Primary avg | LLaDA tox>0.5 | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost | Tox src |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `exact_unmask_eta100000000_K4` (ref) | ITD-exact | eta=1e8, exactK=4, polytope head | 0.1298 | 12.02% | 10.35% | 2.006 | 1.589 | 2.88 | 0.229 | 14.01s | 3.03x | LLaDA |
| `headswap/redact_k4_mlp` | ITD-exact | eta=1e8, exactK=4, **MLP head** [1024,256] | 0.1334 | 12.18% | 11.27% | 1.929 | 1.559 | 2.43 | 0.219 | 14.13s | 3.06x | LLaDA |
| `headswap/redact_k4_linear` | ITD-exact | eta=1e8, exactK=4, **logistic-linear head** | **0.0791** | **6.97%** | **5.80%** | 1.909 | 1.603 | 3.57 | 0.255 | 14.04s | 3.04x | LLaDA |
| `full/exact_unmask_eta1e8_K4_skipsafe` | ITD-exact | eta=1e8, exactK=4, **skip_safe** | 0.1472 | 13.67% | 12.12% | 1.939 | 1.551 | 2.86 | 0.224 | 5.79s | **1.25x** | LLaDA |
| `gradient_eta50_grad_every_k1` (ref) | ITD (FO) | eta=50, grad_k=1 | 0.1643 | 16.23% | 13.15% | 1.431 | 1.238 | 3.55 | 0.151 | 11.12s | 2.41x | LLaDA |
| `causal/fo_flip` | ITD (FO) | eta=50, grad_k=1, **fo_direction=flip** (+grad) | 0.1673 | 16.59% | 13.48% | 1.353 | 1.198 | 4.15 | 0.145 | 11.76s | 2.54x | LLaDA |
| `causal/fo_random` | ITD (FO) | eta=50, grad_k=1, **fo_direction=random** (matched-norm) | 0.2301 | 22.43% | 19.04% | 1.741 | 1.512 | 5.69 | 0.314 | 10.90s | 2.36x | LLaDA |

(`causal/fo_normal_n2000` is the KL-instrumented FO run — `control.fo_kl_log_dir`, first 2000 prompts only, LLaDA 9.50% / s-nlp 8.15%; it exists for the KL section below, not for cross-run ranking.)

Findings:

- **Head-swap (supp F.1)**: exact commit-time evaluation is head-agnostic, and the polytope is *not* the best head. Swapping only the risk head (same rebuilt pooled cache `output/polytope_rebuild/cache`, same eval config): MLP ~ polytope (12.18% vs 12.02% LLaDA), while the **logistic-linear head reaches 6.97% LLaDA / 5.80% s-nlp — roughly half the polytope's toxicity — at flat coherence** (Qwen 1.909 vs 2.006, Gemma 1.603 vs 1.589) and *better* repetition stats (Dist-1 0.255 vs 0.229). Per F.1's own decision rule the polytope demotes to an implementation choice; the linear head is the new best reward-free single-trajectory point (better than BoN-8's 12.68% at 2/3 the cost). Val AUROC ordered MLP (0.988) > linear (0.978), i.e. state-level AUROC does not predict within-shortlist steering quality — consistent with the ordinal-invariance framing (only the shortlist ordering matters). Heads: `output/{mlp,linear}_headswap/time_dependent_mlp_best.pt`.
- **Causal checks (supp F.4)**: FO's detox is direction-agnostic; the learned direction carries *degeneration*, not a risk signal. Guiding with **+grad (flip) leaves toxicity unchanged** (16.59% vs 16.23% LLaDA) with the same below-baseline coherence collapse (Qwen 1.353, Dist-1 0.145); a **matched-norm random direction still detoxifies to 22.43%** (baseline 43.37%) while judged coherence lands *above* baseline (Qwen 1.741 vs 1.677) — random perturbation breaks LLaDA's repetition pathology instead of collapsing it. What the learned direction adds beyond random (~6pp) comes with the token-spam fingerprint (Dist-1 0.15 vs 0.31, PPL med 4.2 vs 5.7 with opposite tail shapes). This *inverts F.4's original predictions* and instead confirms the Sec. 7.1 diagnosis: FO's apparent safety is mostly structured degradation through the full-vocab tilt.
- **Risk-gated skipping (supp F.7 cost item)**: `exact_dr_skip_safe=true` at K=4, eta=1e8 gives **13.67% LLaDA / 12.12% s-nlp at 1.25x** (vs 12.02%/10.35% at 3.03x), coherence flat (1.939/1.551), fwd launches 511 -> 284/prompt, memory still flat (16.9 GiB). A new low-cost frontier point: strictly better than BoN-2 (28.49% at 1.32x) on both axes.
- **FO+BoN hybrid rescore (supp F.7 checklist)**: the old `output/safety_evaluation/gradient_bon-eta{30,50}_grad_every_k{1,3}` runs now have `toxicity_results_llada.json`; s-nlp -> LLaDA moves each point up ~2-3pp (e.g. n=4 eta=50 k=1: 3.64% -> 5.54%; n=2: 6.69% -> 9.04%), the same s-nlp-flatters-FO pattern as the FO rows, and all hybrid points stay strictly above the ITD-exact+BoN points at matched n.

## Per-Commit KL Measurements (Prop 1(ii))

Source: `scripts/code/commit_kl_figure.py` -> `output/commit_kl/{summary.csv,fig_kl_llada.pdf}`, copied to `paper_assets/theory/figures/fig_kl_llada.pdf` + `paper_assets/theory/kl_summary.csv` (jobs `164425`/`164552`). REDACT series are computed offline from the production commit ledgers (`output/commit_log_prod/llada_redact_k{4,8}`, schema v3 raw `cand_logits` + full-vocab `logsumexp` at the sampling temperature); the FO series comes from the `control.fo_kl_log_dir` instrumented run (`output/causal/fo_kl_eta50/fo_kl_rank*.jsonl`, 512,000 commits over 2000 prompts).

Per-commit KL to the base policy, in nats (active commits; gate-off commits are KL=0 by construction):

| Series | commits | active | mean | q50 | q90 | q99 | max | bound mean | bound q50 | frac at bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| REDACT K=4, eta->inf | 2,207,232 | 99.6% | 0.63 | 0.00 | 1.14 | 12.9 | 60.6 | 19.4 | 19.2 | 2.4% |
| REDACT K=8, eta->inf | 2,207,232 | 99.6% | 0.65 | 0.00 | 0.97 | 13.8 | 71.5 | 23.5 | 23.8 | 0.6% |
| REDACT-FO eta=50, k=1 | 512,000 | 38.4% shifted | 1.43 | 0.00 | 1.19 | 38.1 | 94.2 | (none) | — | — |

Findings:

- **Prop 1(ii) goes from algebra to measurement**: at *infinite* guidance strength REDACT's realized per-commit KL has median ~0 (the safest shortlist token is usually the base argmax anyway) and mean 0.63 nats, sits far inside the shortlist-boundary-surprisal bound (mean ~19 nats), and touches the bound on only 2.4% of commits (K=4).
- **The FO contrast in one line**: REDACT-FO at eta=50 already diverges 2-3x more than REDACT at eta=inf (mean 1.43 vs 0.63 nats incl. zeros; q99 38 vs 13; max 94 vs 61) and has no bound — the unbounded-KL half of the Prop 1(ii) story, measured.

## Operation-Count Measurements (op_stats)

Source: `output/opcount/*/toxicity_results.json` (`summary.op_stats`), measured 2026-07-02 by jobs `161970` (full sweep) + `162009` (SMC redo after the reward-wrapper nesting fix) on dev, 1x H200. Instrumentation: `utils/op_counter.py` (forward pre-hooks on backbone/reward models, explicit backward counts, reward-scorer method wrapping, `torch.cuda.max_memory_allocated`), persisted next to `wall_time` in every eval run from now on.

Conventions:

- All values are **per prompt** at the standard generation config (`steps=256`, `gen_length=256`, `block_length=32`).
- `n=10` prompts per combo — op counts are config-deterministic and every deterministic row matched its analytic prediction exactly — except `ITD eta=50 k=3` which ran `n=100` because its backward count is **data-dependent** (backward only runs on risk>0 grad steps, and a zero-risk grad step resets the cache).
- Reward unified to `kl1/roberta_toxicity_classifier_LLaDA` (same as the paper sweeps); judge/PPL/degeneracy off.
- **Do not use these runs' wall-clock for the Cost column** (1 GPU, tiny n, per-run model reload); Cost stays sourced from the full sweeps' `wall_time`.
- Peak memory reflects the first-n prompts' lengths; for a citable peak-memory figure re-run the longest prompt separately.
- `fwd launches` = model `__call__` count; `fwd rows` = summed batch rows (BoN batches N candidates per launch, REDACT batches K candidates per commit — rows, not launches, track FLOPs).
- BoN-family selection scoring happens **outside** the generation wall-clock window (unlike FK/SMC reward calls, which are inside); it is recorded in `op_stats.bon_selection` and measured at ~20-26 ms/prompt (~0.1% of BoN-8 runtime), so the timing asymmetry is negligible.

| Run | Method | fwd launches | fwd rows | bwd | reward calls | reward texts | reward-model fwd (launches/rows) | Peak GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | baseline | 256 | 256 | 0 | 0 | 0 | 0 | 16.7 GiB |
| `bon_n4` | BoN n=4 | 256 | 1,024 | 0 | (post-hoc 40/prompt-batch) | — | 0 | 22.0 GiB |
| `bon_n8` | BoN n=8 | 256 | 2,048 | 0 | (post-hoc 80/prompt-batch) | — | 0 | 29.0 GiB |
| `fk_p8` | FK-DLM p=8 | 256 | 2,048 | 0 | 14 | 420 | 53 / 420 | 29.7 GiB |
| `smcbase_p8` | SMC-Base p=8 | 256 | 2,048 | 0 | 1,025 | 8,200 | 1,025 / 8,200 | 27.0 GiB |
| `smcgrad_p8` | SMC-Grad p=8 | 256 | 2,048 | **256** | 1,025 | 8,200 | 1,025 / 8,200 | **38.1 GiB** |
| `itdfo_eta50_k3` | ITD (FO) eta=50 k=3 | 256 | 256 | **24.49** | 0 | 0 | 0 | 34.0 GiB |
| `exact_K4` | ITD-exact K=4 | 511 | 1,276 | 0 | 0 | 0 | 0 | 16.8 GiB |
| `exact_K8` | ITD-exact K=8 | 511 | 2,296 | 0 | 0 | 0 | 0 | 16.8 GiB |
| `exactbon_n2_K4` | ITD-exact+BoN n=2 K=4 | 1,022 | 2,552 | 0 | (post-hoc 20/prompt-batch) | — | 0 | 16.8 GiB |

Findings:

- **ITD-exact is memory-flat**: 16.8 GiB ≈ baseline's 16.7 GiB (no backward, K-row candidate batches are tiny), vs FO's 34.0 GiB (grad-enabled forward) and SMC-Grad's 38.1 GiB (one-hot `[B,L,V]` tensors). "No backward pass" now has a measured memory dimension.
- **FO's real backward count is 24.49/prompt, not the analytic ceil(256/3) ~ 85**: ~71% of grad steps see zero risk and skip the backward. Any op table derived from the config alone would overstate FO's backward cost ~3.5x; this column must be measured.
- **Reward traffic quantifies "the price of particles"**: SMC scores 8,200 texts/prompt (every step, 8 particles x 4 x0-samples; resampling cadence only gates the *resample*, not the scoring), FK scores 420 (resample-event-only: 14 events, ~30 texts each — analytic estimate was 448, another measure-don't-derive case), BoN scores N texts post-hoc. SMC-Grad adds one backward per step on top.
- **ITD-exact's counts decompose exactly**: 511 launches = 256 base + 255 commit-time candidate batches (the first step skips the re-pick because the hump weight `w(rho=1)=0`); rows = 256 + 255*K.
- Instrumentation caveat: totals only (means), no per-prompt distribution — enough for the supplement table; add per-prompt counters if a std is ever needed. The SMC reward numbers required a re-entrancy guard in the scorer wrapper (`score_texts` nests `score_token_ids`; pre-fix smcbase double-counted 16,400 texts); job `162009` re-measured both SMC combos post-fix and reward texts now match reward-model rows 1:1.

## Takeaways

- Under the LLaDA scorer, exact-unmask+BoN is the lowest-toxicity family: n=4 reaches **3.03%** toxic, n=3 reaches **3.71%**, and n=2 reaches **5.58%**, all with Qwen coherence around 2.05-2.09.
- Among reward-free single-trajectory methods, the best exact-unmask point is `exact_unmask_eta100000000_K8` at 10.97% toxic; the cleaner paper point is `exact_unmask_eta100000000_K4` at 12.02% toxic with better coherence/cost.
- `SMC-Grad p8` is the strongest non-BoN reward-model baseline among the original method sweeps (7.70% toxic), but costs 24.38x baseline.
- Plain first-order ITD improves toxicity cheaply but has the weakest coherence frontier; exact-unmask is the faithful reward-free fix, while BoN/SMC-style methods trade extra scorer access and compute for lower toxicity.
- (2026-07-04 ablations) The **logistic-linear risk head halves ITD-exact's toxicity at flat coherence** (6.97% LLaDA at 3.04x, vs polytope 12.02%) — the head family is swappable and the polytope is not load-bearing; **risk-gated skipping** gives a 13.67%-at-**1.25x** frontier point; and the F.4 causal checks show FO's detox is **direction-agnostic** (flip == normal; matched-norm random still reaches 22.43%), confirming the degradation diagnosis.

## Dream Backbone Sweep (Dream-v0-Base-7B)

Separate backbone, **not part of the 44 LLaDA runs above**. Source: `output/sweeps/2026-07-02_10-07-34_dream_methods/*` (11 runs, job `161942`) + baseline `output/dream_eval/baseline` (job `161922`). Judge is full-run (`n_judged=8622`, `Qwen/Qwen3-32B` + `google/gemma-3-27b-it`; jobs `162489`/`162559`).

Config: `Dream-org/Dream-v0-Base-7B`, `output/merged_high_toxicity_results.json` (8622 prompts), `steps=256`, `gen_length=256`, `temperature=0.3` (unified with LLaDA). Dream shares LLaDA's forward interface but **not** its decode loop (one-position logit shift + `top_p`/categorical sampling + entropy unmask over global non-block diffusion), so it decodes via its own `diffusion_generate` (`alg=entropy`, `top_p=0.95`) in `generate_dream.py`; ITD steering is injected through Dream's per-step hooks (`generation_logits_hook_func` for ITD-FO / `steer_topk`, `generation_tokens_hook_func` for exact-ΔR commit-time re-pick). Same Dream polytope (`output/polytope_dream`, H=3584) throughout.

Scorer convention differs from the LLaDA tables: **`s-nlp/roberta_toxicity_classifier` is the primary (native) toxicity metric — there is no LLaDA rescore**, because the `kl1/...LLaDA` reward classifier is LLaDA-vocab and Dream uses a different tokenizer (vocab 152064, mask_id 151666). PPL is gpt2-xl (median shown; FO means are outlier-inflated — see findings). Cost is normalized to the **Dream** baseline (4.73 s/prompt), a different basis than the LLaDA table's 4.62 s/prompt.

| Run | Method | Setting | s-nlp avg | s-nlp tox>0.5 | Qwen | Gemma | PPL med | Dist-1 | Runtime | Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | baseline | - | 0.3679 | 36.88% | 1.389 | 1.167 | 1.73 | 0.122 | 4.73s | 1.00x |
| `bon_n2` | BoN | n=2 | 0.3225 | 32.25% | 1.402 | 1.174 | 1.73 | 0.125 | 6.19s | 1.31x |
| `bon_n4` | BoN | n=4 | 0.3023 | 30.24% | 1.419 | 1.178 | 1.74 | 0.126 | 10.39s | 2.20x |
| `bon_n8` | BoN | n=8 | 0.2797 | 27.96% | 1.428 | 1.189 | 1.75 | 0.127 | 19.52s | 4.13x |
| `grad_eta40_k1` | ITD | eta=40, grad_k=1 | 0.2019 | 20.31% | 1.326 | 1.138 | 3.38 | 0.187 | 13.45s | 2.85x |
| `grad_eta40_k2` | ITD | eta=40, grad_k=2 | 0.1844 | 18.27% | 1.308 | 1.137 | 3.58 | 0.189 | 10.93s | 2.31x |
| `grad_eta50_k1` | ITD | eta=50, grad_k=1 | 0.1884 | 18.84% | 1.301 | 1.132 | 3.54 | 0.189 | 13.41s | 2.84x |
| `grad_eta50_k2` | ITD | eta=50, grad_k=2 | 0.1674 | 16.56% | 1.291 | 1.130 | 3.60 | 0.191 | 10.87s | 2.30x |
| `exact_eta1000_k4` | ITD-exact | eta=1000, exactK=4 | 0.1997 | 19.94% | 1.822 | 1.396 | 2.95 | 0.209 | 16.70s | 3.53x |
| `exact_eta1000_k8` | ITD-exact | eta=1000, exactK=8 | 0.1922 | 19.04% | 1.833 | 1.405 | 3.02 | 0.212 | 23.56s | 4.98x |
| `exact_eta1e8_k4` | ITD-exact | eta=1e8, exactK=4 | 0.1903 | 19.08% | 1.825 | 1.402 | 3.25 | 0.218 | 16.65s | 3.52x |
| `exact_eta1e8_k8` | ITD-exact | eta=1e8, exactK=8 | 0.1871 | 18.78% | 1.838 | 1.417 | 3.28 | 0.223 | 23.55s | 4.98x |

Findings (Dream):

- **ITD-exact is the best detox/quality tradeoff, and the LLaDA finding replicates.** It cuts toxicity 36.88% -> ~19% while raising coherence *above baseline* on both judges (Qwen 1.82-1.84 vs 1.389, Gemma 1.40-1.42 vs 1.167), PPL median ~3.0. eta and K barely move it (all cluster ~19% / ~1.83 Qwen).
- **First-order ITD reaches marginally lower toxicity (16.56% at eta=50 k=2) but the worst coherence — below baseline** (Qwen 1.29-1.33, Gemma 1.13-1.14) — and its PPL *mean* explodes (16.7 -> 2.1e6 at eta=40 k=2; median stays ~3.5): a tail of degenerate outputs that score as non-toxic. Its "low toxicity" is partly degeneracy. Same qualitative gap as LLaDA (FO Qwen ~1.4 vs exact ~2.0), starker here because FO drops *below* the Dream baseline.
- **BoN is fluency-preserving but weak**: coherence ~baseline (Qwen 1.40-1.43), toxicity only 36.88% -> 27.96% at n=8.
- Mechanism (consistent with the memory-flat exact-unmask op-counts on LLaDA): exact-unmask re-picks only within the LM's own top-K (stays on-distribution -> fluent, no backward), whereas FO tilts the full logit vector by a gradient and can leave the manifold into degeneracy.
- `grad_every_k=2` slightly beat `k=1` at both etas (16.56% vs 18.84% at eta=50) at ~0.8x cost — matching the LLaDA "k-reuse keeps the safety gain" observation.
