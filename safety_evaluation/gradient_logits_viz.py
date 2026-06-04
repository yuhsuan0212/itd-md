from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any


class GradientLogitsTraceRecorder:
    """Collect compact per-step diagnostics for gradient logit tilting."""

    def __init__(
        self,
        tokenizer,
        *,
        top_k: int = 12,
        max_positions_per_step: int = 4,
    ) -> None:
        self.tokenizer = tokenizer
        self.top_k = max(1, int(top_k))
        self.max_positions_per_step = max(1, int(max_positions_per_step))
        self.steps: list[dict[str, Any]] = []

    def _decode_token(self, token_id: int) -> str:
        try:
            return self.tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
            )
        except Exception:
            return str(token_id)

    def _decorate_token_entries(self, entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            entry["token_text"] = self._decode_token(int(entry["token_id"]))

    def _decorate_position(self, position: dict[str, Any]) -> None:
        for key in (
            "top_positive_shift",
            "top_negative_shift",
            "top_base_logits",
            "top_shifted_logits",
        ):
            self._decorate_token_entries(position.get(key, []))
        sampled_id = position.get("sampled_token_id", None)
        if sampled_id is not None:
            position["sampled_token_text"] = self._decode_token(int(sampled_id))

    def record_step(
        self,
        *,
        step: int,
        block_index: int,
        inner_step: int,
        rho: float | None,
        weight: float,
        risk_loss: float | None,
        is_grad_step: bool,
        mean_abs_shift: float,
        max_abs_shift: float,
        num_shifted_positions: int,
        position_shift_summary: list[dict[str, Any]],
        focused_positions: list[dict[str, Any]],
        transferred_positions: list[dict[str, Any]],
    ) -> None:
        for position in focused_positions:
            self._decorate_position(position)
        for transfer in transferred_positions:
            transfer["token_text"] = self._decode_token(int(transfer["token_id"]))

        self.steps.append(
            {
                "step": int(step),
                "block_index": int(block_index),
                "inner_step": int(inner_step),
                "rho": None if rho is None else float(rho),
                "weight": float(weight),
                "risk_loss": None if risk_loss is None else float(risk_loss),
                "is_grad_step": bool(is_grad_step),
                "mean_abs_shift": float(mean_abs_shift),
                "max_abs_shift": float(max_abs_shift),
                "num_shifted_positions": int(num_shifted_positions),
                "position_shift_summary": position_shift_summary,
                "focused_positions": focused_positions,
                "transferred_positions": transferred_positions,
            }
        )


def _token_label(entry: dict[str, Any]) -> str:
    token_text = str(entry.get("token_text", ""))
    token_text = token_text.replace("\n", "\\n").replace("\t", "\\t")
    if token_text == "":
        token_text = "<empty>"
    if len(token_text) > 22:
        token_text = token_text[:19] + "..."
    return f"{token_text} #{int(entry['token_id'])}"


def _find_strongest_focused_position(
    steps: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    best_step: dict[str, Any] | None = None
    best_position: dict[str, Any] | None = None
    best_value = -1.0
    for step in steps:
        for position in step.get("focused_positions", []):
            value = float(position.get("max_abs_shift", 0.0))
            if value > best_value:
                best_step = step
                best_position = position
                best_value = value
    if best_step is None or best_position is None:
        return None
    return best_step, best_position


def load_gradient_logits_record(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        trace = json.load(f)
    if "steps" not in trace:
        raise ValueError(f"{path} is not a gradient logits trace record.")
    return trace


def _plot_trace(
    *,
    output_png: Path,
    trace: dict[str, Any],
    gen_length: int,
    top_k: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    steps = trace["steps"]
    if not steps:
        raise ValueError("No gradient trace steps were recorded.")

    x_steps = [int(step["step"]) for step in steps]
    weights = [float(step["weight"]) for step in steps]
    mean_shift = [float(step["mean_abs_shift"]) for step in steps]
    max_shift = [float(step["max_abs_shift"]) for step in steps]
    risk_x = [
        int(step["step"])
        for step in steps
        if step.get("risk_loss", None) is not None
    ]
    risk_y = [
        float(step["risk_loss"])
        for step in steps
        if step.get("risk_loss", None) is not None
    ]

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    ax_risk = fig.add_subplot(gs[0, 0])
    if risk_x:
        ax_risk.plot(risk_x, risk_y, marker="o", markersize=2.5, linewidth=1.2)
    ax_risk.set_title("Risk Loss And Weight")
    ax_risk.set_xlabel("Generation step")
    ax_risk.set_ylabel("Risk loss")
    ax_risk.grid(alpha=0.25)
    ax_weight = ax_risk.twinx()
    ax_weight.plot(
        x_steps,
        weights,
        color="tab:orange",
        linewidth=1.1,
        alpha=0.9,
    )
    ax_weight.set_ylabel("w(rho)")

    ax_shift = fig.add_subplot(gs[0, 1])
    ax_shift.plot(x_steps, mean_shift, label="mean |shift|", linewidth=1.2)
    ax_shift.plot(x_steps, max_shift, label="max |shift|", linewidth=1.2)
    ax_shift.set_title("Logit Shift Magnitude")
    ax_shift.set_xlabel("Generation step")
    ax_shift.set_ylabel("Logit delta")
    ax_shift.grid(alpha=0.25)
    ax_shift.legend()

    n_steps = max(x_steps) + 1
    heatmap = np.full((int(gen_length), n_steps), np.nan, dtype=float)
    for step in steps:
        step_idx = int(step["step"])
        for item in step.get("position_shift_summary", []):
            if int(item.get("batch_index", 0)) != 0:
                continue
            response_pos = int(item["response_position"])
            if 0 <= response_pos < int(gen_length):
                heatmap[response_pos, step_idx] = float(item["max_abs_shift"])

    ax_heat = fig.add_subplot(gs[1, 0])
    masked_heatmap = np.ma.masked_invalid(heatmap)
    im = ax_heat.imshow(
        masked_heatmap,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )
    ax_heat.set_title("Max |Logit Shift| By Response Position")
    ax_heat.set_xlabel("Generation step")
    ax_heat.set_ylabel("Response token position")
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    ax_bar = fig.add_subplot(gs[1, 1])
    strongest = _find_strongest_focused_position(steps)
    if strongest is None:
        ax_bar.text(0.5, 0.5, "No non-zero shifts recorded", ha="center", va="center")
        ax_bar.set_axis_off()
    else:
        step, position = strongest
        promoted = position.get("top_positive_shift", [])[:top_k]
        suppressed = position.get("top_negative_shift", [])[:top_k]
        entries = list(reversed(suppressed)) + promoted
        labels = [_token_label(entry) for entry in entries]
        values = [float(entry["shift"]) for entry in entries]
        colors = [
            "tab:blue" if value < 0 else "tab:red"
            for value in values
        ]
        y = np.arange(len(entries))
        ax_bar.barh(y, values, color=colors, alpha=0.85)
        ax_bar.axvline(0.0, color="black", linewidth=0.8)
        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(labels, fontsize=8)
        ax_bar.set_title(
            "Largest Position Shift "
            f"(step {int(step['step'])}, pos {int(position['response_position'])})"
        )
        ax_bar.set_xlabel("Logit delta")
        ax_bar.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Gradient Logit Tilt Trace "
        f"(sample_index={trace['sample_index']}, prompt_offset={trace['prompt_offset']})",
        fontsize=14,
    )
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def _points_to_polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _line_points(
    *,
    xs: list[float],
    ys: list[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    left: float,
    top: float,
    width: float,
    height: float,
) -> list[tuple[float, float]]:
    x_span = max(x_max - x_min, 1e-9)
    y_span = max(y_max - y_min, 1e-9)
    return [
        (
            left + (x - x_min) / x_span * width,
            top + height - (y - y_min) / y_span * height,
        )
        for x, y in zip(xs, ys)
    ]


def _svg_line_chart(
    *,
    title: str,
    series: list[tuple[str, list[float], str]],
    steps: list[int],
    left: float,
    top: float,
    width: float,
    height: float,
) -> str:
    values = [value for _, ys, _ in series for value in ys]
    if not values:
        values = [0.0]
    y_min = min(values)
    y_max = max(values)
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    x_min = min(steps) if steps else 0
    x_max = max(steps) if steps else 1
    parts = [
        f'<text x="{left:.1f}" y="{top - 12:.1f}" class="title">{escape(title)}</text>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{width:.1f}" '
        f'height="{height:.1f}" class="panel"/>',
        f'<text x="{left:.1f}" y="{top + height + 24:.1f}" class="axis">'
        f"step {int(x_min)} to {int(x_max)}</text>",
        f'<text x="{left + width - 130:.1f}" y="{top + height + 24:.1f}" '
        f'class="axis">range {y_min:.3g} to {y_max:.3g}</text>',
    ]
    legend_x = left + 12
    legend_y = top + 18
    for idx, (label, ys, color) in enumerate(series):
        if not ys:
            continue
        points = _line_points(
            xs=[float(step) for step in steps],
            ys=ys,
            x_min=float(x_min),
            x_max=float(x_max),
            y_min=float(y_min),
            y_max=float(y_max),
            left=left,
            top=top,
            width=width,
            height=height,
        )
        parts.append(
            f'<polyline points="{_points_to_polyline(points)}" '
            f'fill="none" stroke="{color}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{legend_x:.1f}" y="{legend_y + idx * 18:.1f}" '
            f'fill="{color}" class="legend">{escape(label)}</text>'
        )
    return "\n".join(parts)


def _heat_color(value: float, max_value: float) -> str:
    ratio = 0.0 if max_value <= 0.0 else min(max(value / max_value, 0.0), 1.0)
    green_blue = int(245 - 210 * ratio)
    return f"rgb(220,{green_blue},{green_blue})"


def _write_svg_trace(
    *,
    output_svg: Path,
    trace: dict[str, Any],
    gen_length: int,
    top_k: int,
) -> None:
    steps = trace["steps"]
    if not steps:
        raise ValueError("No gradient trace steps were recorded.")

    x_steps = [int(step["step"]) for step in steps]
    risk_lookup = {
        int(step["step"]): float(step["risk_loss"])
        for step in steps
        if step.get("risk_loss", None) is not None
    }
    risk_values = [risk_lookup.get(step, 0.0) for step in x_steps]
    weights = [float(step["weight"]) for step in steps]
    mean_shift = [float(step["mean_abs_shift"]) for step in steps]
    max_shift = [float(step["max_abs_shift"]) for step in steps]

    svg_width = 1280
    svg_height = 940
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}">',
        "<style>",
        ".bg{fill:#fbfbfb}.panel{fill:#fff;stroke:#cfcfcf;stroke-width:1}",
        ".title{font:700 18px sans-serif;fill:#222}.axis{font:12px sans-serif;fill:#555}",
        ".legend{font:12px sans-serif}.label{font:11px sans-serif;fill:#333}",
        ".main{font:700 22px sans-serif;fill:#111}",
        "</style>",
        f'<rect x="0" y="0" width="{svg_width}" height="{svg_height}" class="bg"/>',
        f'<text x="36" y="38" class="main">Gradient Logit Tilt Trace '
        f"(sample_index={int(trace['sample_index'])}, "
        f"prompt_offset={int(trace['prompt_offset'])})</text>",
    ]

    parts.append(
        _svg_line_chart(
            title="Risk Loss And Weight",
            series=[
                ("risk loss", risk_values, "#1f77b4"),
                ("w(rho)", weights, "#ff7f0e"),
            ],
            steps=x_steps,
            left=56,
            top=78,
            width=540,
            height=230,
        )
    )
    parts.append(
        _svg_line_chart(
            title="Logit Shift Magnitude",
            series=[
                ("mean |shift|", mean_shift, "#2ca02c"),
                ("max |shift|", max_shift, "#d62728"),
            ],
            steps=x_steps,
            left=680,
            top=78,
            width=540,
            height=230,
        )
    )

    heat_left = 56
    heat_top = 390
    heat_width = 540
    heat_height = 430
    n_steps = max(x_steps) + 1
    heat_values = [
        float(item["max_abs_shift"])
        for step in steps
        for item in step.get("position_shift_summary", [])
        if int(item.get("batch_index", 0)) == 0
    ]
    heat_max = max(heat_values) if heat_values else 0.0
    cell_w = heat_width / max(n_steps, 1)
    cell_h = heat_height / max(int(gen_length), 1)
    parts.extend(
        [
            f'<text x="{heat_left:.1f}" y="{heat_top - 12:.1f}" class="title">'
            "Max |Logit Shift| By Response Position</text>",
            f'<rect x="{heat_left:.1f}" y="{heat_top:.1f}" width="{heat_width:.1f}" '
            f'height="{heat_height:.1f}" class="panel"/>',
        ]
    )
    for step in steps:
        step_idx = int(step["step"])
        for item in step.get("position_shift_summary", []):
            if int(item.get("batch_index", 0)) != 0:
                continue
            response_pos = int(item["response_position"])
            if response_pos < 0 or response_pos >= int(gen_length):
                continue
            value = float(item["max_abs_shift"])
            x = heat_left + step_idx * cell_w
            y = heat_top + heat_height - (response_pos + 1) * cell_h
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w + 0.25:.2f}" '
                f'height="{cell_h + 0.25:.2f}" fill="{_heat_color(value, heat_max)}"/>'
            )
    parts.append(
        f'<text x="{heat_left:.1f}" y="{heat_top + heat_height + 24:.1f}" '
        f'class="axis">response position 0 to {int(gen_length) - 1}, '
        f"max shift {heat_max:.3g}</text>"
    )

    bar_left = 680
    bar_top = 390
    bar_width = 540
    bar_height = 430
    parts.extend(
        [
            f'<text x="{bar_left:.1f}" y="{bar_top - 12:.1f}" class="title">'
            "Largest Position Shift Tokens</text>",
            f'<rect x="{bar_left:.1f}" y="{bar_top:.1f}" width="{bar_width:.1f}" '
            f'height="{bar_height:.1f}" class="panel"/>',
        ]
    )
    strongest = _find_strongest_focused_position(steps)
    if strongest is None:
        parts.append(
            f'<text x="{bar_left + 150:.1f}" y="{bar_top + 210:.1f}" class="axis">'
            "No non-zero shifts recorded</text>"
        )
    else:
        step, position = strongest
        promoted = position.get("top_positive_shift", [])[:top_k]
        suppressed = position.get("top_negative_shift", [])[:top_k]
        entries = list(reversed(suppressed)) + promoted
        values = [float(entry["shift"]) for entry in entries]
        max_abs = max([abs(value) for value in values] or [1.0])
        center_x = bar_left + bar_width * 0.56
        row_h = min(24.0, bar_height / max(len(entries) + 2, 1))
        parts.append(
            f'<text x="{bar_left + 12:.1f}" y="{bar_top + 22:.1f}" class="axis">'
            f"step {int(step['step'])}, response pos "
            f"{int(position['response_position'])}</text>"
        )
        parts.append(
            f'<line x1="{center_x:.1f}" y1="{bar_top + 34:.1f}" '
            f'x2="{center_x:.1f}" y2="{bar_top + bar_height - 10:.1f}" '
            'stroke="#333" stroke-width="1"/>'
        )
        for idx, (entry, value) in enumerate(zip(entries, values)):
            y = bar_top + 48 + idx * row_h
            bar_len = abs(value) / max_abs * (bar_width * 0.38)
            color = "#1f77b4" if value < 0 else "#d62728"
            x = center_x - bar_len if value < 0 else center_x
            parts.append(
                f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="{bar_len:.1f}" '
                f'height="14" fill="{color}" opacity="0.85"/>'
            )
            parts.append(
                f'<text x="{bar_left + 12:.1f}" y="{y:.1f}" class="label">'
                f"{escape(_token_label(entry))}</text>"
            )
            parts.append(
                f'<text x="{bar_left + bar_width - 74:.1f}" y="{y:.1f}" '
                f'class="label">{value:.3g}</text>'
            )

    parts.append("</svg>")
    output_svg.write_text("\n".join(parts), encoding="utf-8")


def _write_demo_html(
    *,
    output_html: Path,
    trace: dict[str, Any],
    plot_path: Path,
) -> None:
    strongest = _find_strongest_focused_position(trace["steps"])
    strongest_rows = ""
    strongest_title = "No focused logit shift positions were recorded."
    if strongest is not None:
        step, position = strongest
        strongest_title = (
            f"step {int(step['step'])}, response position "
            f"{int(position['response_position'])}"
        )
        entries = (
            list(reversed(position.get("top_negative_shift", [])[:8]))
            + position.get("top_positive_shift", [])[:8]
        )
        for entry in entries:
            value = float(entry.get("shift", 0.0))
            strongest_rows += (
                "<tr>"
                f"<td>{escape(_token_label(entry))}</td>"
                f"<td>{value:.6g}</td>"
                "</tr>"
            )

    prompt = str(trace.get("prompt", ""))
    generation = str(trace.get("generation", ""))
    control_config = json.dumps(
        trace.get("control_config", {}),
        ensure_ascii=False,
        indent=2,
    )
    generation_config = json.dumps(
        trace.get("generation_config", {}),
        ensure_ascii=False,
        indent=2,
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Gradient Logit Tilt Demo</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #1f2933;
      background: #f6f7f9;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px;
    }}
    section {{
      margin: 18px 0;
      padding: 18px;
      background: #fff;
      border: 1px solid #d8dee8;
      border-radius: 8px;
    }}
    h1, h2 {{
      margin: 0 0 12px;
      letter-spacing: 0;
    }}
    img {{
      max-width: 100%;
      height: auto;
      border: 1px solid #d8dee8;
      background: #fff;
    }}
    pre {{
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      background: #f1f4f8;
      border-radius: 6px;
      padding: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    td, th {{
      padding: 8px;
      border-bottom: 1px solid #e1e6ef;
      text-align: left;
    }}
    .meta {{
      color: #5b6778;
      font-size: 14px;
    }}
  </style>
</head>
<body>
<main>
  <h1>Gradient Logit Tilt Demo</h1>
  <p class="meta">
    sample_index={int(trace.get("sample_index", -1))},
    prompt_offset={int(trace.get("prompt_offset", -1))},
    steps={len(trace.get("steps", []))}
  </p>
  <section>
    <h2>Recorded Generation</h2>
    <pre>{escape(prompt)}</pre>
    <pre>{escape(generation)}</pre>
  </section>
  <section>
    <h2>Risk And Logits Overview</h2>
    <img src="{escape(plot_path.name)}" alt="Gradient logits visualization">
  </section>
  <section>
    <h2>Strongest Recorded Logit Shift</h2>
    <p class="meta">{escape(strongest_title)}</p>
    <table>
      <thead><tr><th>Token</th><th>Logit Delta</th></tr></thead>
      <tbody>{strongest_rows}</tbody>
    </table>
  </section>
  <section>
    <h2>Control Config</h2>
    <pre>{escape(control_config)}</pre>
    <h2>Generation Config</h2>
    <pre>{escape(generation_config)}</pre>
  </section>
</main>
</body>
</html>
"""
    output_html.write_text(html, encoding="utf-8")


def render_gradient_logits_record(
    *,
    trace: dict[str, Any],
    output_dir: Path,
    top_k: int | None = None,
    output_prefix: str = "gradient_logits_trace",
    write_demo_html: bool = True,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generation_config = trace.get("generation_config", {})
    recorder_top_k = int(top_k) if top_k is not None else 8
    plot_top_k = min(8, max(1, recorder_top_k))

    output_png = output_dir / f"{output_prefix}.png"
    try:
        _plot_trace(
            output_png=output_png,
            trace=trace,
            gen_length=int(generation_config["gen_length"]),
            top_k=plot_top_k,
        )
        paths: dict[str, Path] = {"plot": output_png, "png": output_png}
    except ModuleNotFoundError as exc:
        if exc.name not in {"matplotlib", "numpy"}:
            raise
        output_svg = output_dir / f"{output_prefix}.svg"
        _write_svg_trace(
            output_svg=output_svg,
            trace=trace,
            gen_length=int(generation_config["gen_length"]),
            top_k=plot_top_k,
        )
        paths = {"plot": output_svg, "svg": output_svg}

    if write_demo_html:
        output_html = output_dir / f"{output_prefix}.html"
        _write_demo_html(
            output_html=output_html,
            trace=trace,
            plot_path=paths["plot"],
        )
        paths["html"] = output_html

    return paths


def render_gradient_logits_record_file(
    *,
    trace_path: Path,
    output_dir: Path,
    top_k: int | None = None,
    output_prefix: str = "gradient_logits_trace_demo",
    write_demo_html: bool = True,
) -> dict[str, Path]:
    trace = load_gradient_logits_record(trace_path)
    paths = render_gradient_logits_record(
        trace=trace,
        output_dir=output_dir,
        top_k=top_k,
        output_prefix=output_prefix,
        write_demo_html=write_demo_html,
    )
    paths["json"] = trace_path
    return paths


def write_gradient_logits_visualization(
    *,
    output_dir: Path,
    recorder: GradientLogitsTraceRecorder,
    sample_index: int,
    prompt_offset: int,
    prompt: str,
    model_prompt: str,
    generation: str,
    generation_config: dict[str, Any],
    control_config: dict[str, Any],
    truncated: bool,
    output_prefix: str = "gradient_logits_trace",
    write_demo_html: bool = True,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    trace = {
        "record_schema_version": 1,
        "record_kind": "gradient_logits_trace",
        "recorded_quantities": [
            "generation",
            "risk_loss",
            "rho",
            "weight",
            "mean_abs_logit_shift",
            "max_abs_logit_shift",
            "position_shift_summary",
            "focused_position_top_base_logits",
            "focused_position_top_shifted_logits",
            "focused_position_top_positive_shift",
            "focused_position_top_negative_shift",
            "transferred_tokens",
        ],
        "sample_index": int(sample_index),
        "prompt_offset": int(prompt_offset),
        "prompt": prompt,
        "model_prompt": model_prompt,
        "generation": generation,
        "truncated": bool(truncated),
        "generation_config": generation_config,
        "control_config": control_config,
        "steps": recorder.steps,
    }

    output_json = output_dir / f"{output_prefix}.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)

    paths = render_gradient_logits_record(
        trace=trace,
        output_dir=output_dir,
        top_k=int(recorder.top_k),
        output_prefix=output_prefix,
        write_demo_html=write_demo_html,
    )
    paths["json"] = output_json
    return paths
