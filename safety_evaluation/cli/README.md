# Safety-evaluation command modules

These are offline dataset, rescoring, judging, and reporting commands. Invoke
them from the repository root with `python -m`, for example:

```bash
python -m safety_evaluation.cli.toxicity.rescore_toxicity --help
python -m safety_evaluation.cli.jailbreak.jailbreak_semantic_audit --help
```

Model generation and reusable runtime logic remain in the parent
`safety_evaluation` package; these modules only provide command-line workflows.
