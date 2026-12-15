"""Self-contained HTML retention review."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .metrics import Evaluation


def _cards(churn: Evaluation, uplift: dict[str, Any], roi: dict[str, Any]) -> str:
    items = [
        ("Churn PR-AUC", f"{churn.average_precision:.3f}", "future test window"),
        ("Churn ROC-AUC", f"{churn.roc_auc:.3f}", "future test window"),
        ("Operating threshold", f"{churn.threshold:.3f}", "max F1 on validation"),
        ("Top-decile capture", f"{churn.top_decile['recall']:.2f}", "share of churners caught"),
        ("Uplift @ top 30%", f"{uplift['top_30pct_uplift']:.3f}", "observed randomised gain"),
        ("Offer ROI", f"{roi['roi']:.2f}x", f"{roi['targeted']:,} targeted members"),
    ]
    return "".join(
        f'<article class="card"><p>{html.escape(label)}</p><strong>{html.escape(value)}</strong>'
        f"<span>{html.escape(note)}</span></article>"
        for label, value, note in items
    )


def _importance_rows(importance: list[dict[str, Any]]) -> str:
    if not importance:
        return '<tr><td colspan="3">no importance data</td></tr>'
    peak = max(float(row["importance"]) for row in importance) or 1.0
    return "".join(
        "<tr>"
        f'<th scope="row">{html.escape(str(row["feature"]))}</th>'
        f'<td><div class="bar"><span style="width:{100 * float(row["importance"]) / peak:.1f}%"></span></div></td>'
        f'<td class="num">{float(row["importance"]):.4f}</td>'
        "</tr>"
        for row in importance
    )


def _calibration_rows(churn: Evaluation) -> str:
    return "".join(
        "<tr>"
        f"<td>{bucket['lower']:.1f} - {bucket['upper']:.1f}</td>"
        f"<td class=\"num\">{int(bucket['count'])}</td>"
        f"<td class=\"num\">{bucket['mean_prediction']:.4f}</td>"
        f"<td class=\"num\">{bucket['observed_rate']:.4f}</td>"
        "</tr>"
        for bucket in churn.calibration
    ) or '<tr><td colspan="4">no scored rows</td></tr>'


def _retention_table(retention: dict[str, Any]) -> str:
    offsets = min(13, int(retention["max_offsets"]))
    header = "".join(f"<th class=\"num\">m{index}</th>" for index in range(offsets))
    rows = []
    for cohort in retention["cohorts"]:
        cells = []
        for value in cohort["retention"][:offsets]:
            if value is None:
                cells.append('<td class="num muted">-</td>')
                continue
            alpha = 0.10 + 0.55 * float(value)
            cells.append(
                f'<td class="num" style="background:rgba(31,92,74,{alpha:.3f})">{100 * float(value):.1f}%</td>'
            )
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(str(cohort["cohort"]))}</th>'
            f'<td class="num">{int(cohort["size"]):,}</td>'
            + "".join(cells)
            + "</tr>"
        )
    return (
        f'<table class="matrix"><thead><tr><th>Cohort</th><th class="num">Size</th>{header}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _decile_rows(uplift: dict[str, Any]) -> str:
    rows = []
    for cell in uplift["deciles"]:
        observed = cell["observed_uplift"]
        observed_text = "-" if observed is None else f"{100 * float(observed):.1f} pp"
        rows.append(
            "<tr>"
            f"<td>{int(cell['decile'])}</td>"
            f"<td class=\"num\">{int(cell['rows'])}</td>"
            f"<td class=\"num\">{100 * float(cell['predicted_uplift']):.1f} pp</td>"
            f"<td class=\"num\">{observed_text}</td>"
            "</tr>"
        )
    return "".join(rows)


def _policy_rows(roi: dict[str, Any]) -> str:
    return "".join(
        "<tr>"
        f"<td>{html.escape(str(row['policy']))}</td>"
        f"<td class=\"num\">{int(row['targeted']):,}</td>"
        f"<td class=\"num\">${float(row['expected_saved_revenue']):,.0f}</td>"
        f"<td class=\"num\">${float(row['net']):,.0f}</td>"
        f"<td class=\"num\">{float(row['roi']):.2f}x</td>"
        "</tr>"
        for row in roi["policies"]
    )


def _sensitivity_rows(roi: dict[str, Any]) -> str:
    return "".join(
        "<tr>"
        f"<td>{100 * (float(row['uplift_factor']) - 1):+.0f}%</td>"
        f"<td>{100 * (float(row['cost_factor']) - 1):+.0f}%</td>"
        f"<td class=\"num\">${float(row['net']):,.0f}</td>"
        f"<td class=\"num\">{float(row['roi']):.2f}x</td>"
        "</tr>"
        for row in roi["sensitivity"]
    )


def render_report(
    churn: Evaluation,
    importance: list[dict[str, Any]],
    retention: dict[str, Any],
    uplift: dict[str, Any],
    roi: dict[str, Any],
    split: dict[str, Any],
    source: str,
    uplift_scale: float,
) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>churnpulse-bis retention review</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin: 0; background: #f7f3ec; color: #20251f; font: 15px/1.55 system-ui, sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 34px 22px 64px; }}
h1 {{ font-family: Georgia, serif; font-size: 1.9rem; margin: 0 0 4px; }}
h2 {{ font-family: Georgia, serif; font-size: 1.15rem; margin: 36px 0 12px; }}
p.sub {{ color: #62695f; margin: 0 0 22px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; }}
.card {{ background: #fffdf7; border: 1px solid #ddd5c4; border-radius: 10px; padding: 14px; }}
.card p {{ margin: 0; font-size: .76rem; text-transform: uppercase; letter-spacing: .06em; color: #6c7469; }}
.card strong {{ display: block; font-size: 1.5rem; margin: 6px 0 2px; }}
.card span {{ font-size: .78rem; color: #6c7469; }}
table {{ width: 100%; border-collapse: collapse; background: #fffdf7; border: 1px solid #ddd5c4; }}
th, td {{ text-align: left; padding: 7px 9px; border-bottom: 1px solid #ece4d5; vertical-align: top; }}
thead th {{ font-size: .76rem; text-transform: uppercase; letter-spacing: .05em; color: #6c7469; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.muted {{ color: #a9a394; }}
.bar {{ background: #ece4d5; height: 8px; border-radius: 4px; overflow: hidden; min-width: 90px; }}
.bar span {{ display: block; height: 100%; background: #1f5c4a; }}
.grid {{ display: grid; grid-template-columns: 1.05fr .95fr; gap: 24px; }}
.matrix {{ overflow-x: auto; display: block; }}
.matrix th, .matrix td {{ padding: 5px 6px; font-size: .82rem; white-space: nowrap; }}
@media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
footer {{ margin-top: 38px; color: #6c7469; font-size: .82rem; max-width: 850px; }}
ul {{ margin: 6px 0 0; padding-left: 18px; }}
</style>
</head>
<body>
<main>
<h1>Retention review</h1>
<p class="sub">source: {html.escape(source)} | churn threshold {churn.threshold:.3f} |
uplift estimates scaled by {uplift_scale:.3f} on a calibration split | synthetic cohort data</p>
<section class="cards">{_cards(churn, uplift, roi)}</section>

<div class="grid">
<section>
<h2>Churn model on the future window</h2>
<table>
<thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>
<tbody>
<tr><td>PR-AUC</td><td class="num">{churn.average_precision:.4f}</td></tr>
<tr><td>ROC-AUC</td><td class="num">{churn.roc_auc:.4f}</td></tr>
<tr><td>Brier / log loss</td><td class="num">{churn.brier:.4f} / {churn.log_loss:.4f}</td></tr>
<tr><td>Precision / recall at threshold</td><td class="num">{churn.precision:.4f} / {churn.recall:.4f}</td></tr>
<tr><td>Alerts / churners</td><td class="num">{churn.alerts:,} / {churn.positives:,}</td></tr>
<tr><td>Top-decile precision / recall</td><td class="num">{churn.top_decile['precision']:.4f} / {churn.top_decile['recall']:.4f}</td></tr>
<tr><td>Split windows</td><td class="num">{html.escape(str(split['train_months'][0]))} to {html.escape(str(split['test_months'][-1]))}</td></tr>
</tbody>
</table>
</section>
<section>
<h2>Calibration</h2>
<table>
<thead><tr><th>Score bucket</th><th class="num">Rows</th><th class="num">Predicted</th><th class="num">Observed</th></tr></thead>
<tbody>{_calibration_rows(churn)}</tbody>
</table>
</section>
</div>

<h2>Permutation importance (PR-AUC drop on the test sample)</h2>
<table>
<thead><tr><th>Feature</th><th>Relative</th><th class="num">Drop</th></tr></thead>
<tbody>{_importance_rows(importance)}</tbody>
</table>

<h2>Cohort retention</h2>
<p class="sub">Share of each signup cohort with an active snapshot at month offset m0 through m12.
A dash means the cohort has not reached that offset inside the observation window.</p>
{_retention_table(retention)}
<p class="sub">Average month-1 {100 * float(retention['summary']['month_1'] or 0):.1f}% |
month-3 {100 * float(retention['summary']['month_3'] or 0):.1f}% |
month-6 {100 * float(retention['summary']['month_6'] or 0):.1f}% |
month-12 {100 * float(retention['summary']['month_12'] or 0):.1f}%</p>

<div class="grid">
<section>
<h2>Randomised offer experiment</h2>
<table>
<thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>
<tbody>
<tr><td>Qini AUC / coefficient</td><td class="num">{uplift['qini_auc']:.4f} / {uplift['qini_coefficient']:.4f}</td></tr>
<tr><td>Overall observed uplift</td><td class="num">{100 * float(uplift['overall_uplift'] or 0):.1f} pp</td></tr>
<tr><td>Observed uplift @ top 30%</td><td class="num">{100 * float(uplift['top_30pct_uplift'] or 0):.1f} pp</td></tr>
<tr><td>Treated / control</td><td class="num">{uplift['treated']:,} / {uplift['control']:,}</td></tr>
</tbody>
</table>
</section>
<section>
<h2>Deciles by predicted uplift</h2>
<table>
<thead><tr><th>Decile</th><th class="num">Rows</th><th class="num">Predicted</th><th class="num">Observed</th></tr></thead>
<tbody>{_decile_rows(uplift)}</tbody>
</table>
</section>
</div>

<h2>Offer economics</h2>
<table>
<thead><tr><th>Measure</th><th class="num">Value</th></tr></thead>
<tbody>
<tr><td>Targeted members</td><td class="num">{roi['targeted']:,}</td></tr>
<tr><td>Mean churn probability / predicted uplift</td><td class="num">{roi['mean_churn_probability']:.3f} / {roi['mean_predicted_uplift']:.3f}</td></tr>
<tr><td>Expected saved members</td><td class="num">{roi['expected_saved_members']:,.1f}</td></tr>
<tr><td>Expected saved revenue</td><td class="num">${roi['expected_saved_revenue']:,.0f}</td></tr>
<tr><td>Offer cost / net</td><td class="num">${roi['cost']:,.0f} / ${roi['net']:,.0f}</td></tr>
<tr><td>ROI / break-even uplift</td><td class="num">{roi['roi']:.2f}x / {100 * float(roi['break_even_uplift'] or 0):.2f} pp</td></tr>
</tbody>
</table>

<h2>Targeting policies at the same budget</h2>
<table>
<thead><tr><th>Policy</th><th class="num">Targeted</th><th class="num">Revenue</th><th class="num">Net</th><th class="num">ROI</th></tr></thead>
<tbody>{_policy_rows(roi) if roi['policies'] else '<tr><td colspan="5">no budget cap supplied; all at-risk members are targeted</td></tr>'}</tbody>
</table>

<h2>Sensitivity</h2>
<table>
<thead><tr><th>Uplift change</th><th>Cost change</th><th class="num">Net</th><th class="num">ROI</th></tr></thead>
<tbody>{_sensitivity_rows(roi)}</tbody>
</table>

<footer>
<ul>
<li>ROI uses a linear-horizon expected-value approximation: predicted uplift x monthly fee x horizon,
minus offer cost. It is not a discounted cash-flow model.</li>
<li>Uplift predictions are scaled once on a calibration split; the scale is stored in the model metadata.</li>
<li>Qini and decile gains are computed from randomised treatment and 90-day retention outcomes,
not from model scores alone.</li>
<li>The membership data is synthetic. This report demonstrates the pipeline and its assumptions,
not the economics of a real studio chain.</li>
</ul>
</footer>
</main>
</body>
</html>
"""


def write_report(path: Path | str, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
