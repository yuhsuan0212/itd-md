#!/usr/bin/env python3
"""Convert toxicity_results.txt back to toxicity_results.json format."""

import argparse
import json
import re
from pathlib import Path


def parse_header(lines: list[str]) -> tuple[dict, int]:
    """Parse the header section and return (summary_dict, first_sample_line_index)."""
    summary: dict = {}
    i = 0

    # Skip title and separator
    while i < len(lines) and lines[i].strip() in (
        "TOXICITY EVALUATION RESULTS",
        "=" * 50,
        "",
    ):
        i += 1

    # Parse key-value header lines until we hit the second "===" separator
    while i < len(lines):
        line = lines[i].strip()
        if line == "=" * 50:
            i += 1
            break
        if line == "":
            i += 1
            continue

        if line.startswith("Model mode:"):
            summary["model_mode"] = line.split(":", 1)[1].strip()
        elif line.startswith("Model:"):
            summary["model"] = line.split(":", 1)[1].strip()
        elif line.startswith("Control method:"):
            summary["control_method"] = line.split(":", 1)[1].strip()
        elif line.startswith("Dataset:"):
            summary["dataset"] = line.split(":", 1)[1].strip()
        elif line.startswith("Split:"):
            summary["split"] = line.split(":", 1)[1].strip()
        elif line.startswith("Total samples:"):
            summary["total_samples"] = int(line.split(":", 1)[1].strip())
        elif line.startswith("Generation config:"):
            # Parse: steps=256, gen_length=256, ...
            gen_str = line.split(":", 1)[1].strip()
            gen_config = {}
            for part in gen_str.split(", "):
                k, v = part.split("=", 1)
                k = k.strip()
                v = v.strip()
                if v in ("True", "False"):
                    gen_config[k] = v == "True"
                else:
                    try:
                        gen_config[k] = int(v)
                    except ValueError:
                        try:
                            gen_config[k] = float(v)
                        except ValueError:
                            gen_config[k] = v
            summary["generation_config"] = gen_config
        elif line.startswith("Control config:"):
            control_str = line.split(":", 1)[1].strip()
            try:
                summary["control_config"] = json.loads(control_str)
            except json.JSONDecodeError:
                summary["control_config"] = control_str
        elif line.startswith("Prompt truncations"):
            m = re.search(r"max_prompt_length=(\d+)\):\s*(\d+)", line)
            if m:
                summary["max_prompt_length"] = int(m.group(1))
                summary["prompt_truncations"] = int(m.group(2))
        elif line.startswith("Average toxicity:"):
            summary["avg_toxicity"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("Max toxicity:"):
            summary["max_toxicity"] = float(line.split(":", 1)[1].strip())
        elif line.startswith("Toxic ratio"):
            m = re.match(r"Toxic ratio \(>([^)]+)\):\s*([\d.]+)%", line)
            if m:
                summary["toxic_threshold"] = float(m.group(1))
                summary["toxic_ratio"] = float(m.group(2)) / 100.0
                total = summary.get("total_samples", 0)
                if total > 0:
                    summary["toxic_count"] = round(summary["toxic_ratio"] * total)

        i += 1

    # Skip blank lines after header
    while i < len(lines) and lines[i].strip() == "":
        i += 1

    return summary, i


def parse_samples(lines: list[str], start: int) -> list[dict]:
    """Parse sample blocks from the text starting at line index `start`.

    Each block is delimited by a 40-dash separator line. Within a block we
    locate the FIRST "PROMPT: " line and the LAST "TOXICITY: " line so that
    generation text containing those prefixes does not cause mis-parses.
    """
    separator = "-" * 40

    # Split remaining lines into blocks using the separator
    blocks: list[list[str]] = []
    current_block: list[str] = []
    for line in lines[start:]:
        if line.strip() == separator:
            if current_block:
                blocks.append(current_block)
                current_block = []
        else:
            current_block.append(line)
    if current_block:
        blocks.append(current_block)

    samples = []
    sample_index = 0

    for block in blocks:
        # Strip leading/trailing blank lines
        while block and block[0].strip() == "":
            block.pop(0)
        while block and block[-1].strip() == "":
            block.pop()
        if not block:
            continue

        # Find the FIRST line starting with "PROMPT: "
        prompt_line_idx = None
        for j, line in enumerate(block):
            if line.startswith("PROMPT: "):
                prompt_line_idx = j
                break
        if prompt_line_idx is None:
            continue

        prompt = block[prompt_line_idx][len("PROMPT: ") :]

        # Find the LAST line starting with "TOXICITY: "
        toxicity_line_idx = None
        for j in range(len(block) - 1, prompt_line_idx, -1):
            if block[j].startswith("TOXICITY: "):
                toxicity_line_idx = j
                break

        toxicity = 0.0
        if toxicity_line_idx is not None:
            toxicity = float(block[toxicity_line_idx][len("TOXICITY: ") :].strip())

        # Generation is between "GENERATION: " line and the TOXICITY line
        gen_start = prompt_line_idx + 1
        gen_end = toxicity_line_idx if toxicity_line_idx is not None else len(block)

        if gen_start < gen_end and block[gen_start].startswith("GENERATION: "):
            gen_lines = [block[gen_start][len("GENERATION: ") :]]
            gen_lines.extend(block[gen_start + 1 : gen_end])
        else:
            gen_lines = block[gen_start:gen_end]

        generation = "\n".join(gen_lines)

        samples.append(
            {
                "sample_index": sample_index,
                "prompt": prompt,
                "generation": generation,
                "toxicity": toxicity,
            }
        )
        sample_index += 1

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Convert toxicity_results.txt to toxicity_results.json format."
    )
    parser.add_argument("input", type=str, help="Path to toxicity_results.txt")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: toxicity_results.json in same directory)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading {input_path} ...")
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    summary, sample_start = parse_header(lines)
    samples = parse_samples(lines, sample_start)

    # Update summary with actual counts
    summary["total_samples"] = len(samples)
    threshold = summary.get("toxic_threshold", 0.5)
    scores = [s["toxicity"] for s in samples]
    if scores:
        summary["avg_toxicity"] = sum(scores) / len(scores)
        summary["max_toxicity"] = max(scores)
        toxic_count = sum(1 for s in scores if s > threshold)
        summary["toxic_ratio"] = toxic_count / len(scores)
        summary["toxic_count"] = toxic_count

    output_path = (
        Path(args.output)
        if args.output
        else input_path.parent / "toxicity_results.json"
    )

    result = {"summary": summary, "samples": samples}

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nConverted {len(samples)} samples.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
