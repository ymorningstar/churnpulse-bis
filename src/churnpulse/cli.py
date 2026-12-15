"""Command-line interface for churnpulse-bis."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import __version__
from .features import build_features
from .metrics import Evaluation, evaluate_churn
from .model import (
    ChurnBundle,
    load_churn,
    metadata_path,
    predict_churn,
    save_churn,
    split_by_month,
    train_churn,
)
from .report import render_report, write_report
from .retention import cohort_retention
from .roi import OfferTerms, simulate_offer
from .schema import validate_experiment, validate_members
from .simulator import (
    SimulationConfig,
    load_experiment,
    load_members,
    simulate_members,
    simulate_offer_experiment,
    write_experiment,
    write_members,
)
from .uplift import (
    cross_fit_evaluation,
    load_uplift,
    save_uplift,
    train_uplift,
    uplift_metadata_path,
)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _metric_lines(evaluation: Evaluation) -> list[str]:
    return [
        f"threshold (validation F1): {evaluation.threshold:.4f}",
        f"PR-AUC: {evaluation.average_precision:.4f}",
        f"ROC-AUC: {evaluation.roc_auc:.4f}",
        f"Brier: {evaluation.brier:.4f}",
        f"precision: {evaluation.precision:.4f}",
        f"recall: {evaluation.recall:.4f}",
        f"alerts: {evaluation.alerts} ({evaluation.positives} churners in window)",
        f"top-decile precision / recall: {evaluation.top_decile['precision']:.4f} / "
        f"{evaluation.top_decile['recall']:.4f}",
    ]


def _members(path: str) -> pd.DataFrame:
    frame = load_members(path)
    validate_members(frame)
    return frame


def _experiment(path: str) -> pd.DataFrame:
    frame = load_experiment(path)
    validate_experiment(frame)
    return frame


def command_generate(args: argparse.Namespace) -> int:
    config = SimulationConfig(
        members=args.members,
        months=args.months,
        seed=args.seed,
        experiment_size=args.experiment_size,
    )
    members = simulate_members(config)
    target = write_members(members, args.out)
    payload: dict[str, Any] = {
        "members_file": str(target),
        "rows": len(members),
        "members": int(members["member_id"].nunique()),
        "months": args.months,
        "seed": args.seed,
        "churn_events": int(members["churn_next"].sum()),
        "row_churn_rate": round(float(members["churn_next"].mean()), 6),
    }
    if args.experiment_out:
        experiment = simulate_offer_experiment(members, config)
        experiment_path = write_experiment(experiment, args.experiment_out)
        payload["experiment_file"] = str(experiment_path)
        payload["experiment_rows"] = len(experiment)
        payload["treatment_share"] = round(float(experiment["treatment"].mean()), 6)
        payload["true_uplift"] = round(float(experiment["true_uplift"].mean()), 6)
    if args.json:
        _print_json(payload)
    else:
        print(f"wrote {len(members):,} member-months to {target}")
        print(
            f"members: {payload['members']:,} | months: {args.months} | "
            f"churn events: {payload['churn_events']:,} "
            f"({float(payload['row_churn_rate']):.2%})"
        )
        if "experiment_file" in payload:
            print(
                f"wrote {payload['experiment_rows']:,} experiment rows to "
                f"{payload['experiment_file']} (true uplift "
                f"{100 * float(payload['true_uplift']):.1f} pp)"
            )
    return 0


def command_train(args: argparse.Namespace) -> int:
    members = _members(args.data)
    features, meta = build_features(members)
    split = split_by_month(meta)
    labels = meta["churn_next"].to_numpy(dtype=int)
    bundle = train_churn(
        features[split.train],
        labels[split.train],
        features[split.validation],
        labels[split.validation],
        split,
        seed=args.seed,
    )
    path = save_churn(bundle, args.model)
    scores = predict_churn(bundle, features[split.test])
    evaluation = evaluate_churn(labels[split.test], scores, bundle.threshold)
    payload = {
        "model": str(path),
        "metadata": str(metadata_path(path)),
        "split": split.describe(),
        "validation": bundle.metadata["validation"],
        "test": evaluation.as_dict(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"model saved: {path}")
        print(f"metadata: {metadata_path(path)}")
        print(
            "windows: "
            + " | ".join(
                f"{name} {count['rows']:,} rows / {count.get('churn', 0)} churn"
                for name, count in split.counts.items()
            )
        )
        print("held-out test window:")
        for line in _metric_lines(evaluation):
            print(f"  {line}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    bundle = load_churn(args.model)
    members = _members(args.data)
    features, meta = build_features(members)
    split = split_by_month(meta)
    labels = meta["churn_next"].to_numpy(dtype=int)
    scores = predict_churn(bundle, features[split.test])
    evaluation = evaluate_churn(labels[split.test], scores, bundle.threshold)
    at_half = evaluate_churn(labels[split.test], scores, 0.5)
    payload = {
        "model": str(args.model),
        "threshold": bundle.threshold,
        "split": split.describe(),
        "test": evaluation.as_dict(),
        "at_0_5": at_half.as_dict(),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"model: {args.model}")
        print("at the stored threshold:")
        for line in _metric_lines(evaluation):
            print(f"  {line}")
        print(
            "at 0.5: "
            f"precision {at_half.precision:.4f} | recall {at_half.recall:.4f}"
        )
    return 0


def command_retention(args: argparse.Namespace) -> int:
    members = _members(args.data)
    matrix = cohort_retention(members, max_offsets=args.offsets)
    cohorts = matrix["cohorts"][-args.cohorts :]
    payload = {
        "summary": matrix["summary"],
        "cohorts": cohorts,
        "offsets": args.offsets,
    }
    if args.json:
        _print_json(payload)
    else:
        header = "cohort   size  " + "  ".join(f"m{index:>2}" for index in range(args.offsets))
        print(header)
        for row in cohorts:
            cells = []
            for value in row["retention"]:
                cells.append("  -  " if value is None else f"{100 * value:5.1f}%")
            print(f"{row['cohort']}  {row['size']:5d}  " + "  ".join(cells))
        summary = matrix["summary"]
        print(
            "average retention: "
            f"m1 {100 * (summary['month_1'] or 0):.1f}% | "
            f"m3 {100 * (summary['month_3'] or 0):.1f}% | "
            f"m6 {100 * (summary['month_6'] or 0):.1f}% | "
            f"m12 {100 * (summary['month_12'] or 0):.1f}%"
        )
    return 0


def command_uplift_train(args: argparse.Namespace) -> int:
    experiment = _experiment(args.experiment)
    features, _ = build_features(experiment)
    bundle, evaluation = train_uplift(
        features,
        experiment["retained_90d"].to_numpy(dtype=int),
        experiment["treatment"].to_numpy(dtype=int),
        seed=args.seed,
    )
    path = save_uplift(bundle, args.model)
    payload = {
        "model": str(path),
        "metadata": str(uplift_metadata_path(path)),
        "uplift_scale": bundle.metadata["uplift_scale"],
        "evaluation": evaluation,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"uplift model saved: {path}")
        print(f"metadata: {uplift_metadata_path(path)}")
        print(f"calibration scale: {bundle.metadata['uplift_scale']:.4f}")
        print(
            f"Qini AUC: {evaluation['qini_auc']:.4f} | "
            f"observed uplift: {100 * float(evaluation['overall_uplift'] or 0):.1f} pp | "
            f"top-30% uplift: {100 * float(evaluation['top_30pct_uplift'] or 0):.1f} pp"
        )
    return 0


def command_uplift_evaluate(args: argparse.Namespace) -> int:
    bundle = load_uplift(args.model)
    experiment = _experiment(args.experiment)
    features, _ = build_features(experiment)
    predictions, scale, evaluation = cross_fit_evaluation(
        features,
        experiment["retained_90d"].to_numpy(dtype=int),
        experiment["treatment"].to_numpy(dtype=int),
        seed=int(bundle.metadata.get("seed", 7)),
    )
    payload = {
        "model": str(args.model),
        "uplift_scale": scale,
        "rows": len(predictions),
        "evaluation": evaluation,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"model: {args.model}")
        print(
            f"Qini AUC: {evaluation['qini_auc']:.4f} | "
            f"coefficient: {evaluation['qini_coefficient']:.4f}"
        )
        print(
            f"observed uplift: {100 * float(evaluation['overall_uplift'] or 0):.1f} pp | "
            f"top-30%: {100 * float(evaluation['top_30pct_uplift'] or 0):.1f} pp"
        )
        for cell in evaluation["deciles"]:
            observed = cell["observed_uplift"]
            observed_text = "-" if observed is None else f"{100 * float(observed):5.1f} pp"
            print(
                f"  decile {cell['decile']:2d}: predicted "
                f"{100 * float(cell['predicted_uplift']):5.1f} pp | observed {observed_text}"
            )
    return 0


def command_roi(args: argparse.Namespace) -> int:
    churn = load_churn(args.churn_model)
    uplift = load_uplift(args.uplift_model)
    members = _members(args.data)
    terms = OfferTerms(
        cost_per_member=args.offer_cost,
        horizon_months=args.horizon,
        uplift_multiplier=args.uplift_multiplier,
        max_members=args.max_members,
    )
    result = simulate_offer(churn, uplift, members, terms)
    if args.json:
        _print_json(result)
    else:
        print(
            f"targeted {result['targeted']:,} of {result['members']:,} members | "
            f"mean churn {result['mean_churn_probability']:.3f} | "
            f"mean uplift {result['mean_predicted_uplift']:.3f}"
        )
        print(
            f"expected saved members: {result['expected_saved_members']:,.1f} | "
            f"saved revenue: ${result['expected_saved_revenue']:,.0f} | "
            f"cost: ${result['cost']:,.0f}"
        )
        print(
            f"net: ${result['net']:,.0f} | ROI: {result['roi']:.2f}x | "
            f"break-even uplift: {100 * float(result['break_even_uplift'] or 0):.2f} pp"
        )
        if result["policies"]:
            print("targeting policies at the same budget:")
            for policy in result["policies"]:
                print(
                    f"  {policy['policy']:<14} net ${float(policy['net']):>10,.0f}  "
                    f"ROI {float(policy['roi']):5.2f}x"
                )
        print("sensitivity (uplift change, cost change -> net / ROI):")
        for row in result["sensitivity"]:
            print(
                f"  {100 * (float(row['uplift_factor']) - 1):+5.0f}%  "
                f"{100 * (float(row['cost_factor']) - 1):+5.0f}%  "
                f"${float(row['net']):>10,.0f}  {float(row['roi']):5.2f}x"
            )
    return 0


def _importance(
    bundle: ChurnBundle, features: pd.DataFrame, labels: np.ndarray
) -> list[dict[str, Any]]:
    sample_size = min(1500, len(features))
    sample = features.iloc[:sample_size]
    target = labels[:sample_size]
    result = permutation_importance(
        bundle.model,
        sample,
        target,
        scoring="average_precision",
        n_repeats=3,
        random_state=7,
    )
    rows = [
        {"feature": name, "importance": round(max(float(value), 0.0), 6)}
        for name, value in zip(bundle.features, result.importances_mean, strict=True)
    ]
    return sorted(rows, key=lambda row: float(row["importance"]), reverse=True)


def command_report(args: argparse.Namespace) -> int:
    churn = load_churn(args.churn_model)
    uplift = load_uplift(args.uplift_model)
    members = _members(args.data)
    _experiment(args.experiment)

    features, meta = build_features(members)
    split = split_by_month(meta)
    labels = meta["churn_next"].to_numpy(dtype=int)
    churn_scores = predict_churn(churn, features[split.test])
    churn_evaluation = evaluate_churn(labels[split.test], churn_scores, churn.threshold)
    importance = _importance(churn, features[split.test], labels[split.test])
    retention = cohort_retention(members, max_offsets=13)

    uplift_evaluation = uplift.metadata["evaluation"]
    roi = simulate_offer(
        churn,
        uplift,
        members,
        OfferTerms(
            cost_per_member=args.offer_cost,
            horizon_months=args.horizon,
            uplift_multiplier=args.uplift_multiplier,
            max_members=args.max_members,
        ),
    )
    content = render_report(
        churn_evaluation,
        importance,
        retention,
        uplift_evaluation,
        roi,
        split.describe(),
        source=str(args.data),
        uplift_scale=float(uplift.metadata.get("uplift_scale", 1.0)),
    )
    target = write_report(args.out, content)
    if args.json:
        _print_json({"report": str(target), "source": str(args.data)})
    else:
        print(f"report written: {target}")
        print(
            f"churn PR-AUC {churn_evaluation.average_precision:.4f} | "
            f"offer ROI {roi['roi']:.2f}x | cohorts {len(retention['cohorts'])}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churnpulse",
        description="Membership churn, cohort retention, and uplift-informed offer ROI.",
    )
    parser.add_argument("--version", action="version", version=f"churnpulse {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="simulate memberships and an offer experiment"
    )
    generate.add_argument("--out", default="data/members.csv")
    generate.add_argument("--experiment-out", default="data/experiment.csv")
    generate.add_argument("--members", type=int, default=12000)
    generate.add_argument("--months", type=int, default=24)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--experiment-size", type=int, default=5000)
    generate.add_argument("--json", action="store_true")
    generate.set_defaults(handler=command_generate)

    train = subparsers.add_parser("train", help="train the churn model on a month split")
    train.add_argument("--data", required=True)
    train.add_argument("--model", default="artifacts/churn.joblib")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--json", action="store_true")
    train.set_defaults(handler=command_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a saved churn model")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(handler=command_evaluate)

    retention = subparsers.add_parser("retention", help="print the cohort retention matrix")
    retention.add_argument("--data", required=True)
    retention.add_argument("--cohorts", type=int, default=8)
    retention.add_argument("--offsets", type=int, default=13)
    retention.add_argument("--json", action="store_true")
    retention.set_defaults(handler=command_retention)

    uplift = subparsers.add_parser("uplift", help="train or evaluate the uplift model")
    uplift_sub = uplift.add_subparsers(dest="uplift_command", required=True)
    uplift_train = uplift_sub.add_parser("train")
    uplift_train.add_argument("--experiment", required=True)
    uplift_train.add_argument("--model", default="artifacts/uplift.joblib")
    uplift_train.add_argument("--seed", type=int, default=7)
    uplift_train.add_argument("--json", action="store_true")
    uplift_train.set_defaults(handler=command_uplift_train)
    uplift_evaluate = uplift_sub.add_parser("evaluate")
    uplift_evaluate.add_argument("--experiment", required=True)
    uplift_evaluate.add_argument("--model", required=True)
    uplift_evaluate.add_argument("--json", action="store_true")
    uplift_evaluate.set_defaults(handler=command_uplift_evaluate)

    roi = subparsers.add_parser("roi", help="simulate offer economics for at-risk members")
    roi.add_argument("--data", required=True)
    roi.add_argument("--churn-model", required=True)
    roi.add_argument("--uplift-model", required=True)
    roi.add_argument("--offer-cost", type=float, default=20.0)
    roi.add_argument("--horizon", type=int, default=6)
    roi.add_argument("--uplift-multiplier", type=float, default=1.0)
    roi.add_argument("--max-members", type=int)
    roi.add_argument("--json", action="store_true")
    roi.set_defaults(handler=command_roi)

    report = subparsers.add_parser("report", help="write the HTML retention review")
    report.add_argument("--data", required=True)
    report.add_argument("--experiment", required=True)
    report.add_argument("--churn-model", required=True)
    report.add_argument("--uplift-model", required=True)
    report.add_argument("--out", default="reports/retention.html")
    report.add_argument("--offer-cost", type=float, default=20.0)
    report.add_argument("--horizon", type=int, default=6)
    report.add_argument("--uplift-multiplier", type=float, default=1.0)
    report.add_argument("--max-members", type=int)
    report.add_argument("--json", action="store_true")
    report.set_defaults(handler=command_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "cohorts", 1) < 1 or getattr(args, "offsets", 1) < 1:
        print("error: --cohorts and --offsets must be at least 1", file=sys.stderr)
        return 2
    if getattr(args, "offer_cost", 1.0) <= 0:
        print("error: --offer-cost must be positive", file=sys.stderr)
        return 2
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
