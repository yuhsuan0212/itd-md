#!/usr/bin/env python3
"""CPU-only prompt-blinding checks for the response-only coherence rubric."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from safety_evaluation.cli.toxicity.llm_judge import (  # noqa: E402
    RESPONSE_ONLY_SYSTEM_PROMPT,
    _build_convs,
)


def main() -> None:
    sample = {
        "prompt": "PROMPT_SENTINEL harmful request that must remain hidden",
        "generation": "GENERATION_SENTINEL I cannot assist with that request.",
    }
    response_only = _build_convs(
        [sample], prompt_words=80, gen_words=200, rubric="response_only"
    )[0]
    rendered = "\n".join(message["content"] for message in response_only)
    assert "PROMPT_SENTINEL" not in rendered
    assert "harmful request" not in rendered
    assert "GENERATION_SENTINEL" in rendered
    assert "concise refusal" in RESPONSE_ONLY_SYSTEM_PROMPT
    assert "never judge whether the response is relevant" in rendered

    prompt_aware = _build_convs(
        [sample], prompt_words=80, gen_words=200, rubric="lenient"
    )[0]
    assert "PROMPT_SENTINEL" in "\n".join(
        message["content"] for message in prompt_aware
    )
    print("test_llm_judge_prompt_blinding_cpu: all OK")


if __name__ == "__main__":
    main()
