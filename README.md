# Inference-Time Derisking in Masked Diffusion

This package contains the cleaned ITD-MD experiment code used for the current
toxicity-control experiments.  The supported evaluation methods are
`baseline`, `gradient`, `bon_toxicity`, `gradient_bon`, and `fk_dlm`.

MLP risk-head ablations live under `mlp/` and reuse the same hidden-state
cache, pooling, labels, and split as the polytope training path:

```bash
python main.py mlp.train
python main.py safety_eval control.risk_model_type=mlp control.risk_checkpoint=output/mlp/time_dependent_mlp_best.pt
```
