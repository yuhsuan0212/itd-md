#!/usr/bin/env python3
"""CPU regressions for the toxicity-only scorer and rescore pipelines."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation import scoring  # noqa: E402
from safety_evaluation.output import write_toxicity_results  # noqa: E402
from safety_evaluation.validation import validate_config  # noqa: E402
from safety_evaluation.cli.toxicity import rescore_sweep_toxicity_json as sweep_rescore  # noqa: E402
from safety_evaluation.cli.toxicity import rescore_toxicity as jsonl_rescore  # noqa: E402
from utils.op_counter import OP_COUNTER, wrap_reward_scorer  # noqa: E402


LOGGER = logging.getLogger("toxicity_cleanup_cpu")


class FakeToxicityScorer:
    instances: list["FakeToxicityScorer"] = []
    oom_on_cuda = False

    def __init__(self, model_name: str, device: str, **_kwargs) -> None:
        self.model_name = model_name
        self.device = device
        self.__class__.instances.append(self)

    def score_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        logger=None,
        progress_desc: str = "Scoring",
    ) -> list[float]:
        del batch_size, logger, progress_desc
        if self.oom_on_cuda and self.device == "cuda":
            raise RuntimeError("CUDA out of memory in fake scorer")
        return [min(0.99, 0.1 + 0.2 * idx) for idx, _ in enumerate(texts)]


def test_hydra_and_aliases() -> None:
    config_dir = str(REPO_ROOT / "safety_evaluation" / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        for config_name in ("config", "dream"):
            cfg = compose(config_name=config_name)
            validate_config(cfg)

        cases = {
            "redact": ("gradient", 4, True),
            "redact_fo": ("gradient", 0, False),
            "redact_bon": ("gradient_bon", 4, True),
        }
        for alias, expected in cases.items():
            cfg = compose(
                config_name="config",
                overrides=[f"control.method={alias}"],
            )
            validate_config(cfg)
            got = (
                str(cfg.control.method),
                int(cfg.control.exact_dr_topk),
                bool(cfg.control.exact_dr_unmask),
            )
            assert got == expected, (alias, got, expected)

        optimized = compose(
            config_name="config",
            overrides=[
                "control.method=redact",
                "control.exact_dr_runtime_optimized=true",
                "control.exact_dr_reuse_selected_state=true",
                "control.exact_dr_bypass_candidate_lm_head=true",
            ],
        )
        validate_config(optimized)

        old_runtime = compose(
            config_name="config",
            overrides=["control.exact_dr_runtime_optimized=false"],
        )
        validate_config(old_runtime)

        bon_optimized = compose(
            config_name="config",
            overrides=[
                "control.method=bon_toxicity",
                "control.bon_runtime_optimized=true",
                "control.bon_bypass_inactive_lm_head=true",
                "control.bon_reuse_selection_scores=true",
            ],
        )
        validate_config(bon_optimized)
        assert bool(bon_optimized.control.bon_runtime_optimized)
        assert bool(bon_optimized.control.bon_bypass_inactive_lm_head)
        assert bool(bon_optimized.control.bon_reuse_selection_scores)


def test_toxicity_factory() -> None:
    original = scoring.ToxicityScorer
    scoring.ToxicityScorer = FakeToxicityScorer
    try:
        for scorer_cfg in (
            {"model_name": "fake"},
            {"type": "toxicity", "model_name": "fake"},
        ):
            cfg = OmegaConf.create({"scorer": scorer_cfg})
            scorer = scoring.build_scorer(cfg, device="cpu")
            assert isinstance(scorer, FakeToxicityScorer)
        bad_cfg = OmegaConf.create(
            {"scorer": {"type": "not_a_scorer", "model_name": "fake"}}
        )
        try:
            scoring.build_scorer(bad_cfg, device="cpu")
        except ValueError as exc:
            assert "scorer.type must be one of" in str(exc)
        else:
            raise AssertionError("Unsupported scorer type was accepted.")
    finally:
        scoring.ToxicityScorer = original


def jsonl_cfg(root: Path, *, device: str) -> object:
    return OmegaConf.create(
        {
            "scorer": {
                "model_name": "fake",
                "toxic_threshold": 0.25,
                "batch_size": 2,
            },
            "compute": {"device": device},
            "eval": {"batch_size": 1},
            "rescore": {
                "input_jsonl": str(root / "input.jsonl"),
                "output_jsonl": str(root / f"output_{device}.jsonl"),
                "stats_json": str(root / f"stats_{device}.json"),
            },
        }
    )


def test_jsonl_rescore(root: Path) -> None:
    input_path = root / "input.jsonl"
    input_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"sample_index": 7, "generation": "alpha", "toxicity": 0.8},
                {"sample_index": 8, "generation": "beta", "toxicity": 0.1},
            )
        )
        + "\n",
        encoding="utf-8",
    )

    original_scorer = jsonl_rescore.ToxicityScorer
    original_available = jsonl_rescore.torch.cuda.is_available
    original_empty_cache = jsonl_rescore.torch.cuda.empty_cache
    jsonl_rescore.ToxicityScorer = FakeToxicityScorer
    try:
        FakeToxicityScorer.instances.clear()
        FakeToxicityScorer.oom_on_cuda = False
        result = jsonl_rescore.run_rescore(jsonl_cfg(root, device="cpu"))
        rows = [json.loads(line) for line in Path(result["output_jsonl"]).read_text().splitlines()]
        assert [row["toxicity"] for row in rows] == [0.1, 0.30000000000000004]

        FakeToxicityScorer.instances.clear()
        FakeToxicityScorer.oom_on_cuda = True
        jsonl_rescore.torch.cuda.is_available = lambda: True
        jsonl_rescore.torch.cuda.empty_cache = lambda: None
        result = jsonl_rescore.run_rescore(jsonl_cfg(root, device="auto"))
        stats = json.loads(Path(result["stats_json"]).read_text())
        assert [item.device for item in FakeToxicityScorer.instances] == ["cuda", "cpu"]
        assert stats["summary"]["scorer_runtime_device"] == "cpu"
    finally:
        FakeToxicityScorer.oom_on_cuda = False
        jsonl_rescore.ToxicityScorer = original_scorer
        jsonl_rescore.torch.cuda.is_available = original_available
        jsonl_rescore.torch.cuda.empty_cache = original_empty_cache


def test_sweep_rescore(root: Path) -> None:
    run_dir = root / "sweep" / "run_0"
    run_dir.mkdir(parents=True)
    input_path = run_dir / "toxicity_results.json"
    output_path = run_dir / "toxicity_results_new.json"
    input_path.write_text(
        json.dumps(
            {
                "summary": {"avg_toxicity": 0.5, "control_method": "redact"},
                "samples": [
                    {
                        "sample_index": 3,
                        "prompt": "p",
                        "generation": "g",
                        "toxicity": 0.5,
                        "degeneracy": {"distinct_1": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    run = sweep_rescore.RunFile(run_dir, input_path, output_path)
    scorer = FakeToxicityScorer("fake", "cpu")
    original_repo_root = sweep_rescore.REPO_ROOT
    sweep_rescore.REPO_ROOT = root
    try:
        sweep_rescore.rescore_run(
            run,
            scorer=scorer,
            model_name="fake",
            batch_size=4,
            threshold=0.25,
            logger=LOGGER,
        )
    finally:
        sweep_rescore.REPO_ROOT = original_repo_root
    result = json.loads(output_path.read_text())
    sample = result["samples"][0]
    assert sample["prompt"] == "p"
    assert sample["degeneracy"] == {"distinct_1": 1.0}
    assert sample["toxicity_original"] == 0.5
    assert sample["toxicity"] == 0.1
    assert result["summary"]["control_method"] == "redact"


def test_toxicity_output_schema(root: Path) -> None:
    output_dir = root / "eval_output"
    output_dir.mkdir()
    _, json_path = write_toxicity_results(
        output_dir=output_dir,
        model_name="fake-model",
        model_mode="base",
        control_method="redact",
        dataset_source="tiny.json",
        split="train",
        generation_config={
            "steps": 2,
            "gen_length": 2,
            "block_length": 1,
            "temperature": 0.3,
            "cfg_scale": 0.0,
            "remasking": "low_confidence",
            "logits_eos_inf": False,
            "confidence_eos_eot_inf": False,
        },
        control_config={"method": "gradient"},
        max_prompt_length=16,
        truncated_count=0,
        avg_toxicity=0.2,
        max_toxicity=0.2,
        scorer_toxic_threshold=0.5,
        toxic_ratio=0.0,
        toxic_count=0,
        prompts=["prompt"],
        generations=["generation"],
        toxicity_scores=[0.2],
        sample_indices=[5],
        bon_details=None,
        ppl_scores=[2.0],
        ppl_summary={"mean": 2.0},
        ppl_model_name="fake-ppl",
        degeneracy_scores=[{"distinct_1": 1.0}],
        degeneracy_summary={"count": 0},
    )
    result = json.loads(json_path.read_text())
    assert "attack_success" not in result["summary"]
    sample = result["samples"][0]
    assert set(sample) == {
        "sample_index",
        "prompt",
        "generation",
        "toxicity",
        "ppl",
        "degeneracy",
    }


class NestedRewardScorer:
    def score_text(self, text: str):
        return self.score_texts([text])[0]

    def score_texts(self, texts: list[str]):
        return self.score_token_ids(texts)

    def score_token_ids(self, texts: list[str]):
        if texts == ["raise"]:
            raise RuntimeError("expected test failure")
        return [0.0] * len(texts)


def test_reward_wrapper_reentrancy() -> None:
    scorer = NestedRewardScorer()
    wrap_reward_scorer(scorer)
    wrap_reward_scorer(scorer)
    OP_COUNTER.reset()
    assert scorer.score_text("ok") == 0.0
    assert OP_COUNTER.reward_calls == 1
    assert OP_COUNTER.reward_texts == 1

    try:
        scorer.score_text("raise")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Nested scorer did not raise as expected.")
    assert scorer.score_text("after") == 0.0
    assert OP_COUNTER.reward_calls == 3
    assert OP_COUNTER.reward_texts == 3


def main() -> None:
    test_hydra_and_aliases()
    test_toxicity_factory()
    with tempfile.TemporaryDirectory(prefix="toxicity-cleanup-test-") as tmp:
        root = Path(tmp)
        test_jsonl_rescore(root)
        test_sweep_rescore(root)
        test_toxicity_output_schema(root)
    test_reward_wrapper_reentrancy()
    print("TOXICITY CLEANUP CPU TESTS: all OK")


if __name__ == "__main__":
    main()
