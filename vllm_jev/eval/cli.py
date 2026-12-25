"""Command-line entry point for live evaluation and offline capture replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

GATE_BOUNDS = {
    "min_accuracy": 1,
    "max_failure_rate": 1,
    "max_ece": 1,
    "max_brier": 2,
    "max_flip_rate": 1,
    "max_prob_diff": 1,
}
FORMATS = ("messages", "clef", "jevany")


class EvalParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _protocol(value):
    from .schema import recognized_protocol

    protocol = recognized_protocol(value)
    if protocol is None:
        raise argparse.ArgumentTypeError(
            f"unknown System One protocol {value!r} "
            "(expected a protocol ID or alias such as 'valen')"
        )
    return protocol


def _parser():
    parser = EvalParser(
        prog="vllm-jev eval",
        allow_abbrev=False,
        description="Evaluate System One answers or score a saved prediction file.",
    )
    parser.add_argument(
        "--list-datasets", action="store_true", help="List adapters and source terms."
    )
    inputs = parser.add_argument_group("inputs")
    inputs.add_argument(
        "--url", metavar="BASE", help="Candidate System One HTTP(S) endpoint."
    )
    inputs.add_argument(
        "--predictions", type=Path, help="Replay a saved candidate JSONL."
    )
    inputs.add_argument(
        "--reference-url",
        metavar="BASE",
        help="Run the same selection on a second endpoint.",
    )
    inputs.add_argument(
        "--compare-predictions", type=Path, help="Compare with saved reference JSONL."
    )
    data = parser.add_argument_group("live dataset selection")
    data.add_argument(
        "--dataset", metavar="NAME", help="Adapter name from --list-datasets."
    )
    data.add_argument(
        "--dataset-dir", type=Path, help="Local dataset root or explicit generic JSONL."
    )
    data.add_argument(
        "--subset", action="append", help="Select a config or slice (repeatable)."
    )
    data.add_argument("--split", help="Dataset split (defaults depend on adapter).")
    data.add_argument("--revision", help="Hub revision (default: main).")
    data.add_argument(
        "--shuffle",
        default=None,
        action="store_true",
        help="Shuffle complete requests before limiting.",
    )
    data.add_argument("--seed", type=int, help="Shuffle seed (default: 0).")
    data.add_argument("--limit", type=int, help="Maximum number of complete states.")
    live = parser.add_argument_group("live transport and wire format")
    live.add_argument(
        "--concurrency", type=int, help="Maximum concurrent requests (default: 1)."
    )
    live.add_argument(
        "--timeout", type=float, help="HTTP timeout in seconds (default: 60)."
    )
    live.add_argument(
        "--header",
        action="append",
        metavar="NAME:VALUE",
        help="Candidate HTTP header (repeatable).",
    )
    live.add_argument(
        "--reference-header",
        action="append",
        metavar="NAME:VALUE",
        help="Live reference HTTP header (repeatable).",
    )
    live.add_argument(
        "--protocol",
        type=_protocol,
        metavar="NAME",
        help="Candidate protocol ID or alias, e.g. valen (default: from /health).",
    )
    live.add_argument(
        "--reference-protocol",
        type=_protocol,
        metavar="NAME",
        help="Live reference protocol ID or alias (default: from its /health).",
    )
    live.add_argument(
        "--media-format", choices=FORMATS, help="Candidate carrier (default: messages)."
    )
    live.add_argument(
        "--reference-media-format",
        choices=FORMATS,
        help="Live reference carrier (inherits candidate format).",
    )
    live.add_argument(
        "--video-capable",
        default=None,
        action="store_true",
        help="Attest video support for each unidentified messages endpoint.",
    )
    live.add_argument(
        "--strip-noul-criteria",
        default=None,
        action="store_true",
        help="Move noul rubrics into the instructions.",
    )
    live.add_argument(
        "--extra-body", metavar="JSON", help="Additional top-level request fields."
    )
    scoring = parser.add_argument_group("scoring and gates")
    scoring.add_argument(
        "--noul-threshold",
        type=float,
        help="P(true) operating threshold (default: 0.5).",
    )
    scoring.add_argument(
        "--ece-bins", type=int, help="Hard-calibration bin count (default: 15)."
    )
    for name, description in (
        ("min_accuracy", "Minimum total eligible accuracy"),
        ("max_failure_rate", "Maximum failed-question fraction"),
        ("max_ece", "Maximum valid hard-origin ECE"),
        ("max_brier", "Maximum valid hard-origin categorical Brier"),
        ("max_flip_rate", "Maximum both-valid A/B flip rate"),
        ("max_prob_diff", "Maximum both-valid A/B coordinate drift"),
    ):
        scoring.add_argument(
            "--" + name.replace("_", "-"), type=float, help=description + "."
        )
    output = parser.add_argument_group("artifacts")
    output.add_argument(
        "--report-json", "--report", type=Path, help="Write the versioned JSON report."
    )
    output.add_argument(
        "--report-md",
        "--markdown-report",
        type=Path,
        help="Write the Markdown summary printed on stdout.",
    )
    output.add_argument(
        "--save-predictions",
        type=Path,
        help="Capture a live candidate in replayable JSONL.",
    )
    output.add_argument(
        "--save-reference-predictions",
        type=Path,
        help="Capture a live reference in replayable JSONL.",
    )
    return parser


def _headers(entries):
    headers = {}
    for entry in entries or ():
        name, sep, value = entry.partition(":")
        if not sep:
            raise ValueError("expected a header in 'Name: value' format")
        headers[name] = value.strip()
    return headers


def _outputs(args):
    return (
        args.report_json,
        args.report_md,
        args.save_predictions,
        args.save_reference_predictions,
    )


def _file_id(path):
    info = path.stat()
    return info.st_dev, info.st_ino


def _check_paths(outputs, inputs):
    destinations = set()
    probe_dirs = {}
    with ExitStack() as cleanup:
        for path in outputs:
            if path is None:
                continue
            path = path.resolve()
            if path.exists():
                if not path.is_file():
                    raise ValueError(f"output must be a file: {path}")
                entry = path
            else:
                if not path.parent.is_dir():
                    raise ValueError(f"missing output directory: {path.parent}")
                # Mirror new basenames on the destination filesystem so it applies
                # its own case and Unicode rules without creating real outputs.
                parent_id = _file_id(path.parent)
                if parent_id not in probe_dirs:
                    probe_dirs[parent_id] = Path(
                        cleanup.enter_context(TemporaryDirectory(dir=path.parent))
                    )
                entry = probe_dirs[parent_id] / path.name
                entry.touch()
            identity = _file_id(entry)
            if identity in destinations:
                raise ValueError(f"output aliases an input or another output: {path}")
            destinations.add(identity)

        if not destinations:
            return
        for path in inputs:
            if path is None:
                continue
            path = Path(path).resolve()
            entry = path
            if not path.exists() and path.parent.is_dir():
                directory = probe_dirs.get(_file_id(path.parent))
                if directory is None:
                    continue
                entry = directory / path.name
            if entry.exists() and _file_id(entry) in destinations:
                raise ValueError(f"output aliases an input or another output: {path}")


def _validate_args(args):
    if (args.url is None) == (args.predictions is None):
        raise ValueError("choose exactly one of --url and --predictions")
    if args.reference_url is not None and (
        args.url is None or args.compare_predictions is not None
    ):
        raise ValueError(
            "--reference-url requires a live candidate and a single reference"
        )
    if args.reference_url is None and any(
        v is not None
        for v in (
            args.reference_header,
            args.reference_media_format,
            args.reference_protocol,
            args.save_reference_predictions,
        )
    ):
        raise ValueError("live reference options require --reference-url")
    if args.url is not None:
        if not args.dataset:
            raise ValueError("--url requires --dataset")
    else:
        for name in (
            "dataset",
            "dataset_dir",
            "subset",
            "split",
            "revision",
            "shuffle",
            "seed",
            "limit",
            "concurrency",
            "timeout",
            "header",
            "media_format",
            "protocol",
            "video_capable",
            "strip_noul_criteria",
            "extra_body",
            "save_predictions",
        ):
            if getattr(args, name) is not None:
                flag = "--" + name.replace("_", "-")
                raise ValueError(f"{flag} requires a live candidate")
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    if args.concurrency is not None and args.concurrency <= 0:
        raise ValueError("--concurrency must be positive")
    if args.timeout is not None and (
        not math.isfinite(args.timeout) or args.timeout <= 0
    ):
        raise ValueError("--timeout must be finite and positive")
    if args.subset and (
        len(set(args.subset)) != len(args.subset)
        or ("all" in args.subset and len(args.subset) > 1)
    ):
        raise ValueError("duplicate subsets and mixing all with components are invalid")
    for name in [*(args.subset or []), args.revision, args.split]:
        if name is not None and not name.strip():
            raise ValueError("subsets, split and revision must be nonblank")
    for gate, maximum in GATE_BOUNDS.items():
        threshold = getattr(args, gate)
        if threshold is not None and not 0 <= threshold <= maximum:
            flag = "--" + gate.replace("_", "-")
            raise ValueError(f"{flag} must be in [0, {maximum}]")
    if (args.max_flip_rate is not None or args.max_prob_diff is not None) and (
        args.reference_url is None and args.compare_predictions is None
    ):
        raise ValueError("A/B gates require a reference")
    _check_paths(
        _outputs(args), (args.predictions, args.compare_predictions, args.dataset_dir)
    )


def _live(args, scoring):
    from .datasets import load_dataset_samples
    from .runner import AccuracyEvalRunner, make_manifest, select_samples
    from .schema import WireOptions, strict_json_loads, validate_extra_body
    from .transport import HttpSystemOneTransport

    overrides = validate_extra_body(
        strict_json_loads(args.extra_body) if args.extra_body is not None else {}
    )
    sides = []
    for url, headers, media_format, protocol in (
        (args.url, args.header, args.media_format, args.protocol),
        (
            args.reference_url,
            args.reference_header,
            args.reference_media_format or args.media_format,
            args.reference_protocol,
        ),
    ):
        if url is not None:
            transport = HttpSystemOneTransport(
                url, timeout=args.timeout or 60, headers=_headers(headers)
            )
            wire = WireOptions(
                protocol=protocol,
                media_format=media_format or "messages",
                video_capable=bool(args.video_capable),
                strip_noul_criteria=bool(args.strip_noul_criteria),
                extra_body=overrides,
            )
            sides.append((transport, wire))

    selected, dataset = load_dataset_samples(
        args.dataset,
        subsets=args.subset,
        split=args.split,
        dataset_dir=args.dataset_dir,
        revision=args.revision or "main",
        limit=None if args.shuffle else args.limit,
    )
    local_inputs = dataset.pop("_local_inputs", ())
    if local_inputs and any(_outputs(args)):
        _check_paths(_outputs(args), local_inputs)
    if args.shuffle:
        selected = select_samples(
            selected, shuffle=True, seed=args.seed or 0, limit=args.limit
        )
    dataset = {
        **dataset,
        "samples_before_selection": dataset["available_samples"],
        "samples_after_selection": len(selected),
        "questions_before_selection": dataset["available_questions"],
        "questions_after_selection": sum(len(sample.questions) for sample in selected),
        "shuffle": bool(args.shuffle),
        "seed": args.seed or 0,
        "limit": args.limit,
    }
    runner = AccuracyEvalRunner(concurrency=args.concurrency or 1)
    return [
        (make_manifest(side, dataset, execution, scoring), execution.results)
        for side, execution in zip(
            ("candidate", "reference"), runner.run_sides(selected, sides)
        )
    ]


def _evaluate(args):
    from .report import compute_eval_report, render_markdown
    from .runner import atomic_output, check_scoring, load_predictions, save_predictions

    _validate_args(args)
    started_at = datetime.now(timezone.utc).isoformat()
    candidate = None
    reference = None
    defaults = {"noul_threshold": 0.5, "ece_bins": 15}
    if args.predictions is not None:
        candidate = load_predictions(args.predictions)
        defaults = candidate[0]["scoring"]
    scoring = {
        name: defaults[name] if getattr(args, name) is None else getattr(args, name)
        for name in ("noul_threshold", "ece_bins")
    }
    check_scoring(**scoring)
    if args.compare_predictions is not None:
        reference = load_predictions(args.compare_predictions)
    if candidate is None:
        sides = _live(args, scoring)
        candidate = sides[0]
        if len(sides) > 1:
            reference = sides[1]
    report = compute_eval_report(
        candidate[1],
        reference[1] if reference else None,
        manifest=candidate[0],
        reference_manifest=reference[0] if reference else None,
        gates={
            name: getattr(args, name)
            for name in GATE_BOUNDS
            if getattr(args, name) is not None
        },
        run={
            "started_at": started_at,
            "candidate_mode": "live" if args.url else "replay",
            "reference_mode": ("live" if args.reference_url else "replay")
            if reference
            else None,
        },
        **scoring,
    )
    markdown = render_markdown(report)
    if args.save_predictions is not None:
        save_predictions(args.save_predictions, *candidate)
    if args.save_reference_predictions is not None:
        save_predictions(args.save_reference_predictions, *reference)
    if args.report_json is not None:
        with atomic_output(args.report_json) as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    if args.report_md is not None:
        with atomic_output(args.report_md) as stream:
            stream.write(markdown)
    print(markdown, end="" if markdown.endswith("\n") else "\n")
    return 0 if all(gate["passed"] for gate in report["gates"]) else 2


def main(argv=None):
    try:
        args = _parser().parse_args(argv)
        if args.list_datasets:
            from .datasets import DatasetRegistry

            for info in DatasetRegistry.list():
                print(f"{info.name} ({info.source})")
                print("  Modalities:", ", ".join(info.modalities))
                print("  Questions:", ", ".join(info.question_types))
                print("  Targets:", ", ".join(info.target_origins))
                print("  License:", info.license_notes)
            return 0
        return _evaluate(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"vllm-jev eval: {exc}", file=sys.stderr)
        return 1
