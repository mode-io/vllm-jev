"""Schedule shared requests and persist the same ordered results used by replay."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import chain, islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

from .schema import (
    EvalSample,
    SampleExecutionResult,
    SampleFailure,
    WireOptions,
    media_provenance,
    normalize_answer,
    preflight_systemone_request,
    prepare_sample,
    question_labels,
    redact_overrides,
    requires_text_projection,
    serialize_prepared_request,
    strict_json_loads,
    structure_fingerprints,
    validate_definition,
    validate_extra_body,
    validate_input_fingerprints,
    validate_prediction,
    validate_slice_tags,
    validate_target,
)
from .transport import (
    EvalTransport,
    TransportResponse,
    http_status_error,
    media_capabilities_from_health,
    protocol_from_health,
)

SCHEMA_VERSION = "vllm-jev-eval-v1"


def select_samples(samples, *, shuffle=False, seed=0, limit=None):
    """Apply selection after grouping and documented source skips."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer")
    selected = []
    seen = set()
    for sample in samples:
        if sample.sample_id in seen:
            raise ValueError("dataset contains duplicate sample IDs")
        seen.add(sample.sample_id)
        if shuffle or limit is None or len(selected) < limit:
            selected.append(sample)
    if shuffle:
        random.Random(seed).shuffle(selected)
        if limit is not None:
            del selected[limit:]
    return selected


class EvalRunner(Protocol):
    def run(
        self,
        samples: list[EvalSample],
        transport: EvalTransport,
        wire_options: WireOptions,
    ) -> list[SampleExecutionResult]: ...


@dataclass
class SideExecution:
    server: dict
    wire: dict
    results: list[SampleExecutionResult]


def _error(kind, message):
    return {"kind": kind, "message": str(message)[:500]}


def _network_error(exc):
    kind = "timeout" if isinstance(exc, TimeoutError) else "connection_error"
    return _error(kind, type(exc).__name__)


def _status(questions):
    successes = sum(q["prediction"] is not None for q in questions)
    if not successes:
        return "failed"
    return "ok" if successes == len(questions) else "partial"


def _execute_side(
    ordinal, sample, prepared, provenance, transport, wire, wire_questions, error
):
    response = None
    body = {}
    if error is None:
        payload = serialize_prepared_request(prepared, wire, wire_questions)
        started = time.monotonic()
        try:
            response = transport.post_systemone(payload)
        except OSError as exc:
            response = TransportResponse(
                error=_network_error(exc),
                elapsed_seconds=time.monotonic() - started,
            )
        if isinstance(response.body, dict):
            body = response.body
        error = response.error or http_status_error(response.http_status)
        if error is None and not isinstance(body.get("answers"), dict):
            error = _error("malformed_response", "response requires an answers map")

    structure = (
        prepared.structure_sha256 if prepared else structure_fingerprints(sample)
    )
    questions = []
    for qid, definition in sample.questions.items():
        failure = error
        prediction = None
        if failure is None:
            if qid not in body["answers"]:
                failure = _error("missing_answer", f"missing answer to {qid!r}")
            else:
                try:
                    prediction = normalize_answer(
                        definition, body["answers"][qid], wire.protocol
                    )
                except ValueError as exc:
                    failure = _error("invalid_answer", exc)
        questions.append(
            {
                "question_id": qid,
                "definition": definition,
                "labels": question_labels(definition),
                "target": sample.targets[qid],
                "slice_tags": sample.question_tags.get(qid, {}),
                "option_ids": sample.option_ids.get(qid),
                "structure_sha256": structure[qid],
                "input_sha256": prepared.input_sha256[qid] if prepared else None,
                "family_input_sha256": (
                    prepared.family_input_sha256.get(qid) if prepared else None
                ),
                "prediction": prediction,
                "error": failure,
            }
        )
    return {
        "record_type": "sample",
        "ordinal": ordinal,
        "sample_id": sample.sample_id,
        "group_id": sample.group_id,
        "family_id": sample.family_id,
        "perturbation": sample.perturbation,
        "option_order": sample.option_order,
        "n_options": sample.n_options,
        "slice_tags": sample.slice_tags,
        "metadata": sample.metadata,
        "media_provenance": provenance,
        "expected_question_ids": list(sample.questions),
        "state_projection": (
            "json_text"
            if not sample.media
            and requires_text_projection(sample.state, wire.protocol)
            else None
        ),
        "questions": questions,
        "request_status": _status(questions),
        "request_error": error,
        "http_status": response.http_status if response else None,
        "elapsed_seconds": response.elapsed_seconds if response else None,
        "model": body.get("model"),
        "usage": body.get("usage"),
        "server_metadata": body.get("metadata"),
        "internal_usage": body.get("internal_usage"),
    }


class AccuracyEvalRunner:
    """Resolve each selected sample once, then run all sides against those bytes."""

    def __init__(self, concurrency=1):
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        self.concurrency = concurrency

    def run(self, samples, transport, wire_options):
        return self.run_sides(samples, [(transport, wire_options)])[0].results

    def run_sides(self, samples, sides):
        executions = []
        clients = []
        for transport, requested in sides:
            try:
                probe = transport.health()
            except OSError as exc:
                probe = {
                    "http_status": None,
                    "metadata": None,
                    "error": _network_error(exc),
                }
            protocol = requested.protocol or protocol_from_health(probe)
            images, video = media_capabilities_from_health(probe)
            wire = replace(
                requested,
                protocol=protocol,
                supports_images=requested.supports_images if images is None else images,
                supports_video=requested.supports_video if video is None else video,
            )
            clients.append((transport, wire))
            executions.append(
                SideExecution(
                    server={
                        "url": getattr(transport, "cleaned_base_url", None),
                        "health": probe,
                        "supports_images": images,
                        "supports_video": video,
                        "protocol": protocol,
                    },
                    wire={
                        "protocol": protocol,
                        "protocol_override": requested.protocol,
                        "media_format": wire.media_format,
                        "video_capable": wire.video_capable,
                        "strip_noul_criteria": wire.strip_noul_criteria,
                        "extra_body": redact_overrides(wire.extra_body),
                        "image_capability": (
                            "unverified"
                            if protocol is None
                            and wire.supports_images is None
                            and wire.media_format == "messages"
                            else None
                        ),
                    },
                    results=[],
                )
            )

        def execute(item):
            ordinal, sample = item
            checked = []
            prepared = None
            preparation_error = None
            provenance = None
            try:
                for transport, wire in clients:
                    try:
                        questions = preflight_systemone_request(sample, wire)
                    except SampleFailure as exc:
                        checked.append((transport, wire, None, _error(exc.kind, exc)))
                    else:
                        checked.append((transport, wire, questions, None))
                if any(error is None for _, _, _, error in checked):
                    prepared = prepare_sample(sample)
            except SampleFailure as exc:
                preparation_error = _error(exc.kind, exc)
                provenance = exc.media_provenance
            except ValueError as exc:
                raise ValueError(f"sample {sample.sample_id!r}: {exc}") from exc
            if provenance is None:
                provenance = media_provenance(sample, prepared)
            return [
                _execute_side(
                    ordinal,
                    sample,
                    prepared,
                    provenance,
                    transport,
                    wire,
                    questions,
                    error or preparation_error,
                )
                for transport, wire, questions, error in checked
            ]

        # Keep at most one pending request per worker. A fatal data error stops
        # further submissions, including on Python versions where map is eager.
        indexed = enumerate(samples)
        ordered = {}
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            pending = {
                pool.submit(execute, item): item[0]
                for item in islice(indexed, self.concurrency)
            }
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    ordered[pending.pop(future)] = future.result()
                for item in islice(indexed, len(done)):
                    pending[pool.submit(execute, item)] = item[0]
        for ordinal in range(len(ordered)):
            for execution, record in zip(executions, ordered.pop(ordinal)):
                execution.results.append(record)
        return executions


def make_manifest(side, dataset, execution, scoring):
    return {
        "record_type": "run",
        "schema_version": SCHEMA_VERSION,
        "side": side,
        "sample_count": len(execution.results),
        "input_hash_version": 1,
        "dataset": dataset,
        "wire": execution.wire,
        "server": execution.server,
        "scoring": scoring,
    }


@contextmanager
def atomic_output(destination):
    """Replace an artifact only after it has been completely written."""
    path = Path(destination)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_predictions(path, manifest, results):
    with atomic_output(path) as stream:
        for record in chain((manifest,), results):
            json.dump(record, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")


def _object(value, name, required=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    missing = set(required).difference(value)
    if missing:
        raise ValueError(f"{name} missing fields {sorted(missing)}")
    return value


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")


def _check_error(error, name):
    _object(error, name, ("kind", "message"))
    _identifier(error["kind"], f"{name}.kind")
    _identifier(error["message"], f"{name}.message")


def check_scoring(noul_threshold, ece_bins):
    if type(noul_threshold) not in (int, float) or not 0 <= noul_threshold <= 1:
        raise ValueError("noul threshold must be in [0, 1]")
    if type(ece_bins) is not int or ece_bins < 1:
        raise ValueError("ECE bins must be a positive integer")


def _check_manifest(record):
    _object(
        record,
        "manifest",
        (
            "side",
            "sample_count",
            "input_hash_version",
            "dataset",
            "server",
            "wire",
            "scoring",
        ),
    )
    if (
        record.get("record_type") != "run"
        or record.get("schema_version") != SCHEMA_VERSION
        or type(record["input_hash_version"]) is not int
        or record["input_hash_version"] != 1
    ):
        raise ValueError("unsupported prediction manifest or input hash version")
    if record["side"] not in ("candidate", "reference"):
        raise ValueError("invalid manifest side")
    if type(record["sample_count"]) is not int or record["sample_count"] < 0:
        raise ValueError("invalid manifest sample_count")
    server = _object(record["server"], "server")
    for key in ("supports_images", "supports_video"):
        if server.get(key) is not None and type(server[key]) is not bool:
            raise ValueError(f"invalid server capability {key}")
    _object(record["dataset"], "dataset", ("name",))
    _identifier(record["dataset"]["name"], "dataset.name")
    wire = _object(record["wire"], "wire", ("media_format",))
    if wire["media_format"] not in ("messages", "clef", "jevany"):
        raise ValueError("invalid manifest media_format")
    for key in ("strip_noul_criteria", "video_capable"):
        if key in wire and type(wire[key]) is not bool:
            raise ValueError(f"invalid wire setting {key}")
    if "extra_body" in wire:
        validate_extra_body(wire["extra_body"])
    scoring = _object(record["scoring"], "scoring", ("noul_threshold", "ece_bins"))
    check_scoring(scoring["noul_threshold"], scoring["ece_bins"])


def _check_question(question):
    _object(
        question,
        "question",
        (
            "question_id",
            "definition",
            "labels",
            "target",
            "slice_tags",
            "option_ids",
            "input_sha256",
            "family_input_sha256",
            "prediction",
            "error",
        ),
    )
    _identifier(question["question_id"], "question_id")
    definition = validate_definition(question["definition"])
    question["definition"] = definition
    labels = question_labels(definition)
    if question["labels"] != labels:
        raise ValueError("stored labels differ from ordered question domain")
    validate_slice_tags(question["slice_tags"])
    if question["option_ids"] is not None:
        _object(question["option_ids"], "option_ids")
    target = _object(
        question["target"],
        "target",
        (
            "target_origin",
            "probabilities",
            "hard_label",
            "accepted_labels",
            "exclude_from_hard_accuracy",
        ),
    )
    question["target"] = validate_target(definition, target, stored=True)
    prediction = question["prediction"]
    error = question["error"]
    if (prediction is None) == (error is None):
        raise ValueError("expected exactly one prediction or error")
    if error is not None:
        _check_error(error, "error")
    else:
        question["prediction"] = validate_prediction(definition, prediction)
    validate_input_fingerprints(question)


def _check_sample(record):
    _object(
        record,
        "sample",
        (
            "sample_id",
            "ordinal",
            "group_id",
            "family_id",
            "perturbation",
            "option_order",
            "slice_tags",
            "questions",
            "request_status",
            "http_status",
            "model",
            "usage",
            "elapsed_seconds",
            "server_metadata",
        ),
    )
    if record.get("record_type") != "sample":
        raise ValueError("expected sample record")
    _identifier(record["sample_id"], "sample_id")
    if type(record["ordinal"]) is not int or record["ordinal"] < 0:
        raise ValueError("invalid sample ordinal")
    for name in ("group_id", "family_id", "perturbation"):
        if record[name] is not None:
            _identifier(record[name], name)
    validate_slice_tags(record["slice_tags"])
    if "media_provenance" in record:
        media = record["media_provenance"]
        if not isinstance(media, list):
            raise ValueError("media_provenance must be an ordered list")
        for item in media:
            _object(item, "media_provenance entry", ("kind",))
            if item["kind"] not in ("image", "video"):
                raise ValueError("invalid media modality")
            digest = item.get("sha256")
            if digest is not None and (
                not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                raise ValueError("invalid media SHA-256")
    questions = record["questions"]
    if not isinstance(questions, list) or not questions:
        raise ValueError("sample needs an ordered nonempty questions list")
    request_error = record.get("request_error")
    if request_error is not None:
        _check_error(request_error, "request_error")
        if record["request_status"] == "ok":
            raise ValueError("successful request_status conflicts with request_error")
    seen = set()
    for q in questions:
        try:
            _check_question(q)
            # V1 captures encode validity through the prediction/error pair.
            if request_error is not None and (
                q.get("valid", False) is not False or q["error"] != request_error
            ):
                raise ValueError("question outcome conflicts with request_error")
        except ValueError as exc:
            qid = q.get("question_id") if isinstance(q, dict) else None
            raise ValueError(f"question {qid!r}: {exc}") from exc
        if q["question_id"] in seen:
            raise ValueError(f"duplicate question ID {q['question_id']!r}")
        seen.add(q["question_id"])
    if "expected_question_ids" in record and record["expected_question_ids"] != [
        q["question_id"] for q in questions
    ]:
        raise ValueError("question outcomes differ from expected_question_ids")
    if _status(questions) != record["request_status"]:
        raise ValueError("request_status conflicts with question outcomes")
    status = record["http_status"]
    if status is not None and (type(status) is not int or not 100 <= status <= 599):
        raise ValueError("invalid HTTP status")
    if status not in (None, 200) and record["request_status"] != "failed":
        raise ValueError("unsuccessful HTTP status with successful predictions")
    elapsed = record["elapsed_seconds"]
    if elapsed is not None and (
        type(elapsed) not in (int, float) or elapsed < 0 or not math.isfinite(elapsed)
    ):
        raise ValueError("invalid elapsed_seconds")


def load_predictions(path):
    """Read and validate a self-contained capture, restoring its ordinal order."""
    manifest = None
    results = []
    ids = set()
    ordinals = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = strict_json_loads(line)
                if manifest is None:
                    _check_manifest(record)
                    manifest = record
                    continue
                _check_sample(record)
                if record["sample_id"] in ids or record["ordinal"] in ordinals:
                    raise ValueError("duplicate sample ID or ordinal")
                ids.add(record["sample_id"])
                ordinals.add(record["ordinal"])
                results.append(record)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if manifest is None:
        raise ValueError(f"{path}: missing run manifest")
    if len(results) != manifest["sample_count"] or ordinals != set(range(len(results))):
        raise ValueError(
            f"{path}: sample count or ordinal coverage differs from manifest"
        )
    dataset = manifest["dataset"]
    for field, count in (
        ("samples_after_selection", len(results)),
        ("questions_after_selection", sum(len(r["questions"]) for r in results)),
    ):
        if field in dataset and (
            type(dataset[field]) is not int or dataset[field] != count
        ):
            raise ValueError(f"{path}: {field} differs from recorded outcomes")
    return manifest, sorted(results, key=lambda record: record["ordinal"])
