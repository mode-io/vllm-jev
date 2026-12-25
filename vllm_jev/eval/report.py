"""Build the v1 accuracy report and render its Markdown summary."""

from __future__ import annotations

import html
import json

from .metrics import ORIGINS, compute_metrics, evaluate_gates


def _provenance(manifest, records):
    server = dict(manifest["server"])
    models = sorted({r["model"] for r in records if isinstance(r.get("model"), str)})
    if models:
        server["response_models"] = models
    return {
        "server": server,
        "dataset": manifest["dataset"],
        "wire": manifest["wire"],
        "capture_side": manifest.get("side"),
        "capture_scoring": manifest["scoring"],
    }


def compute_eval_report(
    results,
    reference_results=None,
    *,
    manifest,
    reference_manifest=None,
    noul_threshold=0.5,
    ece_bins=15,
    gates=None,
    run=None,
):
    """Aggregate canonical sample records from either live inference or saved JSONL."""
    if (reference_results is None) != (reference_manifest is None):
        raise ValueError("a reference requires both records and a manifest")
    results = list(results)
    if reference_results is not None:
        reference_results = list(reference_results)
    candidate = _provenance(manifest, results)
    scoring = {"noul_threshold": noul_threshold, "ece_bins": ece_bins}
    metrics = compute_metrics(
        results,
        candidate["dataset"],
        reference_results=reference_results,
        reference_dataset=reference_manifest["dataset"]
        if reference_manifest is not None
        else None,
        noul_threshold=noul_threshold,
        ece_bins=ece_bins,
    )
    report = {
        "schema_version": "vllm-jev-eval-v1",
        "run": {
            **(run or {}),
            "scoring": scoring,
            "capture_side": candidate["capture_side"],
            "capture_scoring": candidate["capture_scoring"],
            "wire": candidate["wire"],
        },
        "server": candidate["server"],
        "dataset": candidate["dataset"],
        **metrics,
    }
    if reference_manifest is not None:
        report["parity"]["reference"].update(
            _provenance(reference_manifest, reference_results), scoring=scoring
        )
    report["gates"] = evaluate_gates(report, gates or {})
    return report


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    elif isinstance(value, float):
        value = format(value, ".8g")
    return (
        html.escape(str(value), quote=False).replace("|", "&#124;").replace("\n", " ")
    )


def _table(lines, columns, rows):
    lines.extend(
        [
            "",
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
    )
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")


def _side_summary(lines, title, side, wire):
    lines.extend(["", "## " + title])
    dataset = side["dataset"]
    server = side["server"]
    fields = [
        ("Dataset", dataset["name"]),
        ("Subsets", dataset.get("subsets")),
        ("Split", dataset.get("split")),
        ("Revision", dataset.get("revision")),
        ("Source view", dataset.get("source_view")),
        ("Source", dataset.get("source")),
        ("License", dataset.get("license_notes")),
        ("Withheld rows", dataset.get("skipped_withheld")),
        ("Endpoint", server.get("url")),
        ("Protocol", server.get("protocol")),
        ("Reported models", server.get("response_models")),
        ("Wire format", wire.get("media_format")),
        ("Image capability", wire.get("image_capability")),
    ]
    _table(lines, ["Input", "Value"], [(k, v) for k, v in fields if v is not None])

    summary = side["summary"]
    accuracy = side["accuracy"]
    _table(
        lines,
        ["Samples", "Questions", "Valid", "Failed", "Coverage", "Failure rate"],
        [
            (
                summary["sample_count"],
                summary["question_count"],
                summary["valid_questions"],
                summary["failed_questions"],
                summary["question_coverage"],
                summary["failure_rate"],
            )
        ],
    )
    lines.extend(["", "### Accuracy"])
    rows = []
    for label, metrics in (
        ("All eligible", accuracy),
        ("Choice, single label", accuracy["choice"]["top1"]),
        ("Choice, target support", accuracy["choice"]["target_support"]),
        ("Noul", accuracy["noul"]),
        ("Score, single level", accuracy["score"]["top1"]),
    ):
        rows.append(
            (
                label,
                metrics["eligible"],
                metrics["valid"],
                metrics["correct"],
                metrics["accuracy_on_total"],
                metrics["accuracy_on_valid"],
            )
        )
    _table(
        lines,
        [
            "Cohort",
            "Eligible",
            "Valid",
            "Correct",
            "Accuracy on total",
            "Accuracy on valid",
        ],
        rows,
    )
    noul = accuracy["noul"]
    score = accuracy["score"]
    _table(
        lines,
        ["Statistic", "Count", "Value"],
        [
            (
                "Choice macro-F1 (classes)",
                accuracy["choice"]["macro_f1_classes"],
                accuracy["choice"]["macro_f1"],
            ),
            ("Noul true-class F1", noul["single_label_valid"], noul["f1"]),
            (
                "Noul balanced accuracy",
                noul["single_label_valid"],
                noul["balanced_accuracy"],
            ),
            ("Noul AUROC", noul["single_label_valid"], noul["auroc"]),
            ("Expected score MAE", score["score_count"], score["mae"]),
            ("Expected score RMSE", score["score_count"], score["rmse"]),
            ("Expected score Spearman", score["score_count"], score["spearman"]),
        ],
    )
    lines.extend(["", "### Calibration"])
    rows = []
    for origin in ORIGINS:
        bucket = side["calibration"][origin]
        rows.append(
            (
                origin,
                bucket["eligible"],
                bucket["valid"],
                bucket["brier"],
                *(bucket.get(k) for k in ("nll", "ece", "ce", "kl", "tv", "js")),
            )
        )
    _table(
        lines,
        [
            "Origin",
            "Eligible",
            "Valid",
            "Brier",
            "NLL",
            "ECE",
            "CE",
            "KL (nats)",
            "TV",
            "JS (bits)",
        ],
        rows,
    )

    robust = side["robustness"]["option_order"]
    if robust["candidate_family_count"]:
        lines.extend(["", "### Option-order robustness"])
        _table(
            lines,
            [
                "Candidate families",
                "Comparable",
                "Excluded",
                "Agreement",
                "Flip rate",
                "Mean TV",
                "Max TV",
            ],
            [
                tuple(
                    robust[k]
                    for k in (
                        "candidate_family_count",
                        "family_count",
                        "excluded_count",
                        "agreement_rate",
                        "flip_rate",
                        "mean_tv_distance",
                        "max_tv_distance",
                    )
                )
            ],
        )
        if robust["excluded_by_reason"]:
            _table(
                lines, ["Exclusion", "Families"], robust["excluded_by_reason"].items()
            )

    if side["slices"]:
        lines.extend(["", "### Slices"])
        rows = []
        for dimension, values in side["slices"].items():
            for value, group in values.items():
                s, a = group["summary"], group["accuracy"]
                rows.append(
                    (
                        dimension,
                        value,
                        s["question_count"],
                        s["valid_questions"],
                        a["eligible"],
                        a["correct"],
                        a["accuracy_on_total"],
                    )
                )
        _table(
            lines,
            [
                "Dimension",
                "Value",
                "Questions",
                "Valid",
                "Eligible",
                "Correct",
                "Accuracy on total",
            ],
            rows,
        )

    failures = side["failures"]
    if failures["question_count"]:
        lines.extend(
            [
                "",
                "### Failures",
                "",
                f"{failures['sample_count']} samples had failed questions.",
            ]
        )
        _table(
            lines,
            ["Reason", "Questions", "Affected samples"],
            [
                (kind, count, failures["samples_by_reason"][kind])
                for kind, count in failures["by_reason"].items()
            ],
        )
        _table(
            lines,
            ["Sample", "Question", "Reason", "Message"],
            [
                (sample["sample_id"], err["question_id"], err["kind"], err["message"])
                for sample in failures["examples"]
                for err in sample["errors"]
            ],
        )


def render_markdown(report):
    """Format the numbers and provenance already present in the JSON report."""
    lines = ["# System One accuracy evaluation"]
    scoring = report["run"]["scoring"]
    lines.extend(
        [
            "",
            f"Noul threshold {_cell(scoring['noul_threshold'])} · "
            f"ECE bins {_cell(scoring['ece_bins'])}",
        ]
    )
    _side_summary(lines, "Candidate", report, report["run"]["wire"])
    parity = report["parity"]
    if parity is not None:
        ref = parity["reference"]
        _side_summary(lines, "Reference", ref, ref["wire"])
        lines.extend(["", "## Candidate and reference comparison"])
        _table(
            lines,
            ["Pairing outcome", "Questions"],
            [
                (key.replace("_", " "), parity[key])
                for key in (
                    "both_valid",
                    "candidate_only_failed",
                    "reference_only_failed",
                    "both_failed",
                    "unmatched_candidate",
                    "unmatched_reference",
                    "union_count",
                )
            ],
        )
        rows = []
        for label, metric, cohort in (
            ("Argmax agreement", "argmax_agreement_rate", "both_valid"),
            ("Flips", "flip_count", "both_valid"),
            ("Flip rate", "flip_rate", "both_valid"),
            (
                "Mean absolute probability difference",
                "mean_abs_prob_diff",
                "coordinate_count",
            ),
            (
                "P95 absolute probability difference",
                "p95_abs_prob_diff",
                "coordinate_count",
            ),
            (
                "Max absolute probability difference",
                "max_abs_prob_diff",
                "coordinate_count",
            ),
            ("Mean TV", "mean_tv_distance", "both_valid"),
            ("Max TV", "max_tv_distance", "both_valid"),
            ("Mean JS (bits)", "mean_js_divergence", "both_valid"),
            (
                "Mean absolute expected score difference",
                "mean_abs_expected_score_diff",
                "score_pair_count",
            ),
            (
                "Max absolute expected score difference",
                "max_abs_expected_score_diff",
                "score_pair_count",
            ),
            ("Accuracy delta", "accuracy_delta", "matched_accuracy_eligible"),
            ("Brier delta", "brier_delta", "both_valid_hard"),
            ("ECE delta", "ece_delta", "both_valid_hard"),
        ):
            rows.append((label, parity[cohort], parity[metric]))
        _table(lines, ["Paired statistic", "Count", "Value"], rows)
        if parity["flips"]:
            _table(
                lines,
                ["Sample", "Question", "Candidate", "Reference", "TV"],
                [
                    (
                        f["sample_id"],
                        f["question_id"],
                        f["candidate_decision"],
                        f["reference_decision"],
                        f["tv_distance"],
                    )
                    for f in parity["flips"]
                ],
            )
    if report["gates"]:
        lines.extend(["", "## Quality gates"])
        _table(
            lines,
            [
                "Gate",
                "Metric",
                "Cohort",
                "Count",
                "Observed",
                "Threshold",
                "Outcome",
                "Reason",
            ],
            [
                (
                    gate["flag"],
                    gate["metric_path"],
                    gate["cohort"],
                    gate["count"],
                    gate["observed"],
                    f"{gate['comparison']} {gate['threshold']}",
                    "PASS" if gate["passed"] else "FAIL",
                    gate["reason"],
                )
                for gate in report["gates"]
            ],
        )
    return "\n".join(lines) + "\n"
