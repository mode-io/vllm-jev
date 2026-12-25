"""Acceptance tests across live execution, versioned captures, replay and CLI dispatch."""

import base64
import http.client
import http.server
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
import zlib
from itertools import combinations
from pathlib import Path

import pytest

from vllm_jev.eval import AccuracyEvalRunner, EvalSample, WireOptions
from vllm_jev.eval.cli import _check_paths, _parser, _validate_args, main
from vllm_jev.eval.metrics import compute_metrics
from vllm_jev.eval.runner import load_predictions, make_manifest, save_predictions
from vllm_jev.eval.schema import MediaAsset, validate_target
from vllm_jev.eval.transport import TransportResponse

pytestmark = pytest.mark.usefixtures("eval_offline")

# A 1x1 PNG, served unchanged even on installations without Pillow.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2"
    "FAAAAABJRU5ErkJggg=="
)
SCORING = {"noul_threshold": 0.5, "ece_bins": 4}


def sample(sid, qids=("q0",), target=True):
    questions = {qid: {"type": "noul", "instructions": "Is it ready?"} for qid in qids}
    return EvalSample(
        sid,
        sid,
        questions,
        {qid: validate_target(q, target) for qid, q in questions.items()},
    )


class Answers:
    def __init__(self, rows):
        self.rows = iter(rows)

    def health(self):
        return {"http_status": 200, "metadata": {}, "error": None}

    def post_systemone(self, payload):
        answers = {}
        for qid, value in next(self.rows).items():
            kind = payload["questions"][qid]["type"]
            field = "noul" if kind == "noul" else "probabilities"
            answers[qid] = {"type": kind, field: value}
        return TransportResponse(body={"answers": answers}, http_status=200)


def capture(path, cases, side="candidate"):
    samples, answers = zip(*cases)
    (execution,) = AccuracyEvalRunner().run_sides(
        samples, [(Answers(answers), WireOptions())]
    )
    manifest = make_manifest(side, {"name": "jsonl"}, execution, SCORING)
    save_predictions(path, manifest, execution.results)
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def replay(path, report_path, *options):
    return main(
        ["--predictions", str(path), "--report-json", str(report_path), *options]
    )


@pytest.mark.parametrize(
    ("left", "right"),
    list(
        combinations(
            (
                "--save-predictions",
                "--save-reference-predictions",
                "--report",
                "--markdown-report",
            ),
            2,
        )
    ),
)
def test_new_output_names_follow_destination_case_sensitivity(tmp_path, left, right):
    marker = tmp_path / "CaseProbe"
    marker.touch()
    insensitive = (tmp_path / "caseprobe").exists()
    marker.unlink()
    args = _parser().parse_args(
        [
            "--url",
            "http://a",
            "--reference-url",
            "http://b",
            "--dataset",
            "jsonl",
            left,
            str(tmp_path / "Run.jsonl"),
            right,
            str(tmp_path / "run.jsonl"),
        ]
    )
    if insensitive:
        with pytest.raises(ValueError, match="output aliases"):
            _validate_args(args)
    else:
        _validate_args(args)
    assert list(tmp_path.iterdir()) == []


def test_output_identity_preserves_inputs_and_cleans_up_on_error(tmp_path):
    recorded = tmp_path / "input.jsonl"
    recorded.write_bytes(b"original")
    alias = tmp_path / "existing.jsonl"
    os.link(recorded, alias)
    planned = tmp_path / "new.jsonl"
    with pytest.raises(ValueError, match="output aliases"):
        _check_paths([planned, alias], [recorded])
    assert alias.samefile(recorded)
    assert recorded.read_bytes() == b"original"
    assert not planned.exists()


def test_outer_join_uses_sample_and_question_ids_across_shuffled_captures(tmp_path):
    shared = sample("shared", ["q0", "q1", "q2", "q3"])
    other = sample("other")
    candidate = capture(
        tmp_path / "candidate",
        [
            (shared, {"q2": 1, "q0": 0.75}),
            (other, {"q0": 1}),
            (sample("only-left"), {"q0": 0}),
            (sample("reused-id", ["left"]), {"left": 1}),
        ],
    )
    reference = capture(
        tmp_path / "reference",
        [
            (sample("only-right"), {"q0": 1}),
            (sample("reused-id", ["right-1", "right-2"]), {"right-1": 0}),
            (other, {"q0": 1}),
            (shared, {"q1": 1, "q0": 0.25}),
        ],
        "reference",
    )
    for path, seed in [(candidate, 7), (reference, 19)]:
        manifest, *records = read_lines(path)
        random.Random(seed).shuffle(records)
        write_lines(path, [manifest, *records])

    path = tmp_path / "report.json"
    md = tmp_path / "report.md"
    assert (
        replay(
            candidate,
            path,
            "--compare-predictions",
            str(reference),
            "--report-md",
            str(md),
            "--max-flip-rate",
            "0.5",
            "--max-prob-diff",
            "0.5",
        )
        == 0
    )
    report = read_json(path)
    parity = report["parity"]
    counts = {
        "both_valid": 2,
        "candidate_only_failed": 1,
        "reference_only_failed": 1,
        "both_failed": 1,
        "unmatched_candidate": 2,
        "unmatched_reference": 3,
    }
    assert {k: parity[k] for k in counts} == counts
    assert parity["union_count"] == sum(counts.values()) == 10
    markdown = md.read_text(encoding="utf-8")
    for key, value in counts.items():
        assert f"| {key.replace('_', ' ')} | {value} |" in markdown
    assert parity["matched_accuracy_eligible"] == 5
    assert parity["accuracy_delta"] == pytest.approx(1 / 5)
    assert parity["both_valid_hard"] == 2
    assert parity["brier_delta"] == -0.5
    assert parity["ece_delta"] == -0.25
    assert parity["flip_count"] == 1
    assert [(f["sample_id"], f["question_id"]) for f in parity["flips"]] == [
        ("shared", "q0")
    ]
    assert parity["argmax_agreement_rate"] == parity["flip_rate"] == 0.5
    assert parity["coordinate_count"] == 4
    assert parity["mean_abs_prob_diff"] == parity["mean_tv_distance"] == 0.25
    assert parity["max_abs_prob_diff"] == parity["p95_abs_prob_diff"] == 0.5
    assert parity["max_tv_distance"] == 0.5
    assert parity["reference"]["summary"]["question_count"] == 8
    assert all(g["observed"] == g["threshold"] and g["passed"] for g in report["gates"])


@pytest.mark.parametrize(
    "change", ["state", "image bytes", "missing image", "question", "target", "none"]
)
def test_shared_ids_compare_the_logical_input_and_target(tmp_path, change, capsys):
    def with_media(filename, data):
        path = tmp_path / filename
        path.write_bytes(data)
        item = sample("same-id", ["q0", "q1"])
        item.media = [MediaAsset("image", filename, path)]
        return item

    left = with_media("old-name.png", PNG)
    black_pixel = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+k"
        "cQAAAABJRU5ErkJggg=="
    )
    right = with_media("new-name.png", black_pixel if change == "image bytes" else PNG)
    if change == "state":
        right.state = "another scene"
    elif change == "missing image":
        (tmp_path / "new-name.png").unlink()
    elif change == "question":
        right.questions["q1"]["instructions"] = "Is it moving?"
    elif change == "target":
        right.targets["q0"] = validate_target(right.questions["q0"], False)

    candidate = capture(tmp_path / "c", [(left, {"q0": 1})])
    reference = capture(tmp_path / "r", [(right, {"q0": 1})], "reference")
    report = tmp_path / "report"
    rc = replay(candidate, report, "--compare-predictions", str(reference))
    if change == "none":
        assert rc == 0
        assert read_json(report)["parity"]["both_valid"] == 1
    elif change == "missing image":
        assert rc == 0
        parity = read_json(report)["parity"]
        assert parity["reference_only_failed"] == parity["both_failed"] == 1
        assert parity["reference"]["failures"]["by_reason"] == {"missing_media": 2}
    else:
        assert rc == 1
        assert "conflicting" in capsys.readouterr().err


def test_conflicting_semantic_option_ids_are_a_comparison_error(tmp_path, capsys):
    choice = {
        "type": "choice",
        "instructions": "Pick a card.",
        "criteria": {"a": "First", "b": "Second"},
    }
    item = EvalSample(
        "cards",
        "two cards",
        {"pick": choice},
        {"pick": validate_target(choice, "a")},
        option_ids={"pick": {"a": "red", "b": "blue"}},
    )
    answers = {"pick": {"a": 0.75, "b": 0.25}}
    left = capture(tmp_path / "left", [(item, answers)])
    item.option_ids = {"pick": {"a": "blue", "b": "red"}}
    right = capture(tmp_path / "right", [(item, answers)], "reference")
    assert main(["--predictions", str(left), "--compare-predictions", str(right)]) == 1
    assert "conflicting" in capsys.readouterr().err


def test_replay_keeps_stored_probabilities_and_accepts_additive_v1_fields(tmp_path):
    score = {
        "type": "score",
        "instructions": "Rate the result.",
        "criteria": ["low", "high"],
    }
    item = EvalSample(
        "one", "result", {"q0": score}, {"q0": validate_target(score, "0")}
    )
    path = capture(tmp_path / "pred", [(item, {"q0": {"0": 0.7, "1": 0.2999}})])
    manifest, record = read_lines(path)
    manifest["performance"] = {"future_measurement": 123}
    # One normalization of this four-decimal response lands one ULP below 1.
    vector = record["questions"][0]["prediction"]["probabilities"]
    assert math.fsum(vector.values()) == math.nextafter(1.0, 0.0)
    write_lines(path, [manifest, record])
    restored, (result,) = load_predictions(path)
    assert restored["performance"] == manifest["performance"]
    assert result["questions"][0]["prediction"]["probabilities"] == vector


@pytest.mark.parametrize(
    "invalid",
    [
        "duplicate sample",
        "duplicate qid",
        "duplicate ordinal",
        "truncated file",
        "missing outcome",
        "missing input hash",
        "wrong mass",
        "wrong status",
    ],
)
def test_invalid_prediction_files_are_input_errors(tmp_path, invalid, capsys):
    path = capture(tmp_path / "bad", [(sample("one"), {"q0": 1}), (sample("two"), {})])
    rows = read_lines(path)
    q = rows[1]["questions"][0]
    if invalid == "duplicate sample":
        rows[2]["sample_id"] = "one"
    elif invalid == "duplicate qid":
        rows[1]["questions"].append(q)
    elif invalid == "duplicate ordinal":
        rows[2]["ordinal"] = 0
    elif invalid == "truncated file":
        rows.pop()
    elif invalid == "missing outcome":
        rows[1]["questions"].clear()
    elif invalid == "missing input hash":
        q["input_sha256"] = None
    elif invalid == "wrong mass":
        q["prediction"]["probabilities"]["false"] = 0.00001
    elif invalid == "wrong status":
        rows[2]["request_status"] = "ok"
    write_lines(path, rows)
    assert main(["--predictions", str(path)]) == 1
    assert str(path) in capsys.readouterr().err


@pytest.mark.parametrize(
    ("answers", "status"), [({"a": 1, "b": 1}, "ok"), ({"b": 1}, "partial")]
)
def test_replay_rejects_predictions_alongside_request_error(
    tmp_path, answers, status, capsys
):
    path = capture(tmp_path / "pred", [(sample("one", ("a", "b")), answers)])
    manifest, record = read_lines(path)
    assert record["request_status"] == status
    record["request_error"] = {"kind": "timeout", "message": "request timed out"}
    for question in record["questions"]:
        if question["prediction"] is None:
            question["error"] = record["request_error"]
    write_lines(path, [manifest, record])
    assert main(["--predictions", str(path), "--max-failure-rate", "0"]) == 1
    assert "request_error" in capsys.readouterr().err


@pytest.mark.parametrize(
    "request_error",
    [
        "timeout",
        {"kind": "timeout"},
        {"kind": "", "message": "failed"},
        {"kind": "timeout", "message": 1},
    ],
)
def test_replay_validates_request_error_structure(tmp_path, request_error):
    path = capture(tmp_path / "pred", [(sample("one"), {})])
    manifest, record = read_lines(path)
    record["request_error"] = request_error
    write_lines(path, [manifest, record])
    with pytest.raises(ValueError, match="request_error[ .]"):
        load_predictions(path)


@pytest.mark.parametrize(
    "changed_fields",
    [
        {"error": {"kind": "connection_error", "message": "request timed out"}},
        {"error": {"kind": "timeout", "message": "another failure"}},
        {"valid": True},
    ],
)
def test_replay_requires_each_question_to_match_request_failure(
    tmp_path, changed_fields
):
    path = capture(tmp_path / "pred", [(sample("one", ("a", "b")), {})])
    manifest, record = read_lines(path)
    record["request_error"] = {"kind": "timeout", "message": "request timed out"}
    for question in record["questions"]:
        question["error"] = record["request_error"]
    record["questions"][1].update(changed_fields)
    write_lines(path, [manifest, record])
    with pytest.raises(ValueError, match="question 'b'.*request_error"):
        load_predictions(path)


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (TimeoutError(), "timeout"),
        (ConnectionError(), "connection_error"),
        (TransportResponse(http_status=422), "http_422"),
        (TransportResponse(body={}), "malformed_response"),
        (TransportResponse(body={"answers": {}}), "missing_answer"),
        (TransportResponse(body={"answers": {"q0": {}}}), "invalid_answer"),
    ],
)
def test_post_preparation_failures_require_input_hash(tmp_path, response, kind):
    class FailedRequest(Answers):
        def post_systemone(self, payload):
            if isinstance(response, OSError):
                raise response
            return response

    (side,) = AccuracyEvalRunner().run_sides(
        [sample("same-id")], [(FailedRequest([]), WireOptions())]
    )
    path = tmp_path / "capture.jsonl"
    manifest = make_manifest("candidate", {"name": "jsonl"}, side, SCORING)
    save_predictions(path, manifest, side.results)
    _, records = load_predictions(path)
    question = records[0]["questions"][0]
    assert question["error"]["kind"] == kind
    assert question["input_sha256"]
    question["input_sha256"] = None
    save_predictions(path, manifest, records)
    with pytest.raises(ValueError, match=f"{kind} requires input_sha256"):
        load_predictions(path)
    with pytest.raises(ValueError, match="input_sha256"):
        compute_metrics(records, "jsonl", reference_results=side.results)


@pytest.mark.parametrize(
    "kind", ["missing_media", "media_error", "unsupported_modality"]
)
def test_local_failures_require_structure_hash(tmp_path, kind):
    item = sample("visual")
    if kind == "missing_media":
        item.media = [MediaAsset("image", "absent.png", tmp_path / "absent.png")]
    elif kind == "media_error":
        item.media = [MediaAsset("image", "bad.png", lambda: zlib.decompress(b"bad"))]
    else:
        item.media = [MediaAsset("video", "clip.mp4", b"\x00\x00\x00\x18ftypisom")]
    path = capture(tmp_path / "capture.jsonl", [(item, {})])
    manifest, records = load_predictions(path)
    question = records[0]["questions"][0]
    assert question["error"]["kind"] == kind
    assert question["structure_sha256"]
    assert question["input_sha256"] is None
    del question["structure_sha256"]
    save_predictions(path, manifest, records)
    with pytest.raises(ValueError, match=f"{kind} requires structure_sha256"):
        load_predictions(path)


def test_rsijev_protocol_override_preserves_negative_vision_declaration():
    item = sample("visual")
    item.media = [MediaAsset("image", "image.png", PNG)]
    endpoint = Answers([])
    endpoint.health = lambda: {
        "metadata": {"protocol": "rsijev_xattn_v1", "vision": False}
    }
    (side,) = AccuracyEvalRunner().run_sides(
        [item], [(endpoint, WireOptions(protocol="rsijev"))]
    )
    assert side.server["supports_images"] is False
    assert side.results[0]["request_error"]["kind"] == "unsupported_modality"
    assert side.results[0]["http_status"] is None


def test_preflight_rejects_schema_and_repeated_occurrences_before_reading_media():
    item = sample("visual", ["q0", "q1"])
    part = {"type": "image_url", "image_url": {"url": "repeat.png"}}
    item.state = {"messages": [{"role": "user", "content": [part] * 5}]}
    item.media = [
        MediaAsset("image", "repeat.png", lambda: pytest.fail("read rejected image"))
    ]
    results = AccuracyEvalRunner().run_sides(
        [item],
        [
            (Answers([]), WireOptions(media_format="jevany")),
            (Answers([]), WireOptions(protocol="rsijev")),
        ],
    )
    for side, kind in zip(results, ("unsupported_schema", "unsupported_modality")):
        (record,) = side.results
        assert record["request_error"]["kind"] == kind
        assert record["http_status"] is None
        assert len(record["media_provenance"]) == 5
        for question in record["questions"]:
            assert question["input_sha256"] is None
            assert question["structure_sha256"]
            assert question["error"]["kind"] == kind


@pytest.mark.parametrize("missing", [False, True])
def test_only_compatible_side_uses_prepared_media(missing):
    reads = []

    def image():
        reads.append("image")
        if missing:
            raise FileNotFoundError
        return PNG

    item = sample("visual")
    item.media = [MediaAsset("image", "image.png", image)]
    candidate, reference = AccuracyEvalRunner().run_sides(
        [item],
        [
            (Answers([]), WireOptions(supports_images=False)),
            (Answers([{"q0": 1}]), WireOptions(protocol="rsijev")),
        ],
    )
    assert reads == ["image"]
    (rejected,) = candidate.results
    (allowed,) = reference.results
    assert rejected["request_error"]["kind"] == "unsupported_modality"
    assert rejected["http_status"] is None
    structure = rejected["questions"][0]["structure_sha256"]
    assert structure and structure == allowed["questions"][0]["structure_sha256"]
    if missing:
        assert allowed["request_error"]["kind"] == "missing_media"
    else:
        assert allowed["request_status"] == "ok"
        assert allowed["questions"][0]["input_sha256"]


def test_pairing_media_read_failure_requires_common_structure_hash(tmp_path):
    item = sample("visual")
    item.media = [MediaAsset("image", "image.png", PNG)]
    candidate_path = capture(tmp_path / "candidate", [(item, {"q0": 1})])
    candidate_manifest, candidate = load_predictions(candidate_path)
    item.state = "a different scene"
    item.media = [MediaAsset("image", "image.png", tmp_path / "absent.png")]
    reference_path = capture(tmp_path / "reference", [(item, {})], "reference")
    _, reference = load_predictions(reference_path)
    with pytest.raises(ValueError, match="conflicting structure_sha256"):
        compute_metrics(candidate, "jsonl", reference_results=reference)
    del candidate[0]["questions"][0]["structure_sha256"]
    save_predictions(candidate_path, candidate_manifest, candidate)
    _, candidate = load_predictions(candidate_path)
    with pytest.raises(ValueError, match="structure_sha256 on both sides"):
        compute_metrics(candidate, "jsonl", reference_results=reference)


def test_zero_both_valid_and_soft_only_gate_exit_codes(tmp_path):
    soft = sample(
        "teacher",
        target={
            "target_origin": "teacher_soft",
            "hard_label": True,
            "probabilities": {"false": 0.25, "true": 0.75},
        },
    )
    candidate = capture(tmp_path / "c", [(soft, {"q0": 0.75})])
    reference = capture(tmp_path / "r", [(soft, {})], "reference")
    path = tmp_path / "report"
    compare = ("--compare-predictions", str(reference))
    assert replay(candidate, path, *compare) == 0
    flags = ["--max-ece", "--max-brier", "--max-prob-diff", "--max-flip-rate"]
    for flag in flags:
        assert replay(candidate, path, *compare, flag, "0") == 2
        report = read_json(path)
        (gate,) = report["gates"]
        assert gate["flag"] == flag
        assert gate["observed"] is None and gate["count"] == 0
        assert not gate["passed"] and "insufficient" in gate["reason"].lower()
    parity = report["parity"]
    assert parity["both_valid"] == parity["flip_count"] == 0
    assert parity["reference_only_failed"] == 1
    assert parity["accuracy_delta"] == 1
    assert parity["flips"] == []
    for metric in (
        "argmax_agreement_rate",
        "flip_rate",
        "mean_abs_prob_diff",
        "p95_abs_prob_diff",
        "max_abs_prob_diff",
        "mean_tv_distance",
        "max_tv_distance",
        "mean_js_divergence",
        "brier_delta",
        "ece_delta",
    ):
        assert parity[metric] is None
    assert report["calibration"]["teacher_soft"]["valid"] == 1
    assert (
        report["calibration"]["hard"]["ece"]
        is report["calibration"]["hard"]["brier"]
        is None
    )


def test_concurrent_completion_preserves_selection_and_bounded_failure_order():
    samples = [sample(str(i)) for i in range(60)]
    expected_ids = [item.sample_id for item in samples]
    expected_report = None
    for seed in (7, 11):
        rng = random.Random(seed)
        delays = [rng.uniform(0, 0.003) for _ in samples]
        finished = threading.Event()
        completed = []

        class DelayedAnswers(Answers):
            def post_systemone(self, payload):
                index = int(payload["state"])
                if index == 0:
                    assert finished.wait(5), "selected requests should run concurrently"
                time.sleep(delays[index])
                completed.append(str(index))
                finished.set()
                answers = {} if index % 10 else {"q0": {"type": "noul", "noul": 1}}
                return TransportResponse(body={"answers": answers}, http_status=200)

        rows = AccuracyEvalRunner(4).run(samples, DelayedAnswers([]), WireOptions())
        assert completed != expected_ids
        assert sorted(completed, key=int) == expected_ids
        assert [r["sample_id"] for r in rows] == expected_ids
        assert [r["ordinal"] for r in rows] == list(range(60))
        report = compute_metrics(rows, {"name": "jsonl"})
        failures = report["failures"]
        assert failures["question_count"] == 54
        assert [r["sample_id"] for r in failures["examples"]] == [
            sid for sid in expected_ids if int(sid) % 10
        ][:50]
        if expected_report is not None:
            assert report == expected_report
        expected_report = report


@pytest.fixture
def http_endpoint(eval_offline, monkeypatch):
    calls = []
    release = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            calls.append((self.path, None, self.headers))
            health = {
                "/mac/health": b'{"status":"ok"}',
                "/named/health": b'{"protocol":"clef_joint_v1"}',
            }
            self.reply(200, health.get(self.path, b""))

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload, self.headers))
            state = payload["state"]
            if state == "reject" or (
                self.path == "/mac/v1/systemone"
                and isinstance(state, dict)
                and "messages" not in state
            ):
                self.reply(422, b'{"detail":"invalid request"}')
            elif state == "unavailable":
                self.reply(503, b"temporarily unavailable")
            elif state == "timed out":
                # Stall the body after the client has observed the status.
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                release.wait(10)
            elif state == "bad unicode":
                self.reply(200, rb'{"metadata":{"label":"\ud800"},"answers":{}}')
            elif state == "bad json":
                self.reply(200, b'{"answers":{},"answers":{}}')
            else:
                body = {
                    "model": "fixture-model",
                    "answers": {
                        k: {"type": "noul", "noul": 0.75} for k in payload["questions"]
                    },
                    "usage": {"tokens": 83, "custom": {"cached": 4}},
                    "metadata": {"engine": "test", "device": "cpu"},
                }
                self.reply(200, json.dumps(body).encode())

    # HTTPServer normally resolves its own name. This endpoint needs no DNS.
    monkeypatch.setattr(socket, "getfqdn", lambda host: host)
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), Handler, bind_and_activate=False
    )
    thread = None
    try:
        try:
            server.server_bind()
        except PermissionError:
            # Confined CI can prohibit TCP listeners. Keep the production HTTP client,
            # handler, headers, body reads and real socket timeouts on this path.
            address = ("127.0.0.1", 80)

            def socket_pair(connection):
                assert (connection.host, connection.port) == address
                client, peer = socket.socketpair()
                client.settimeout(connection.timeout)
                server.process_request(peer, address)
                connection.sock = client

            monkeypatch.setattr(http.client.HTTPConnection, "connect", socket_pair)
        else:
            address = server.server_address
            eval_offline.add(address)
            server.server_activate()
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.01}
            )
            thread.start()
        yield f"http://127.0.0.1:{address[1]}", calls
    finally:
        release.set()
        if thread is not None:
            server.shutdown()
            thread.join()
        server.server_close()


def dataset_row(state, qids=("q0",), *, image=False):
    row = {
        "id": state,
        "state": state,
        "questions": sample(state, qids).questions,
        "targets": dict.fromkeys(qids, True),
    }
    if image:
        row["media"] = [{"type": "image", "path": "image.png"}]
    return row


@pytest.mark.parametrize(
    ("left", "right", "options", "valen_side"),
    [
        ("mac", "named", ["--protocol", "valen"], 0),
        ("named", "mac", ["--reference-protocol", "valen_qwen_v1"], 1),
        ("named", "named", ["--protocol", "valen"], 0),
    ],
)
def test_protocol_override_projects_structured_state_per_side(
    tmp_path, http_endpoint, left, right, options, valen_side
):
    url, calls = http_endpoint
    state = {
        "question": "Which material conducts electricity?",
        "choices": ["copper", "wood"],
    }
    dataset = tmp_path / "data.jsonl"
    write_lines(dataset, [{**dataset_row("arc-example"), "state": state}])
    report = tmp_path / "report.json"
    captures = [tmp_path / "candidate.jsonl", tmp_path / "reference.jsonl"]
    assert (
        main(
            [
                "--url",
                f"{url}/{left}",
                "--reference-url",
                f"{url}/{right}",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(dataset),
                *options,
                "--report-json",
                str(report),
                "--save-predictions",
                str(captures[0]),
                "--save-reference-predictions",
                str(captures[1]),
                "--max-failure-rate",
                "0",
            ]
        )
        == 0
    )

    states = [payload["state"] for _, payload, _ in calls if payload is not None]
    assert json.loads(states[valen_side]) == state
    assert states[1 - valen_side] == state
    result = read_json(report)
    assert result["parity"]["both_valid"] == 1
    reference = result["parity"]["reference"]
    for side, (wire, server) in enumerate(
        [
            (result["run"]["wire"], result["server"]),
            (reference["wire"], reference["server"]),
        ]
    ):
        override = "valen_qwen_v1" if side == valen_side else None
        assert wire["protocol_override"] == override
        assert wire["protocol"] == server["protocol"] == (override or "clef_joint_v1")
        manifest, (record,) = load_predictions(captures[side])
        assert manifest["wire"] == wire
        assert record["state_projection"] == ("json_text" if override else None)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--protocol", "valenn"], "unknown System One protocol"),
        (["--reference-protocol", " "], "unknown System One protocol"),
        (
            ["--predictions", "saved.jsonl", "--protocol", "valen"],
            "requires a live candidate",
        ),
        (
            ["--url", "http://localhost", "--reference-protocol", "valen"],
            "require --reference-url",
        ),
    ],
)
def test_protocol_flag_errors(args, message, capsys):
    assert main(args) == 1
    assert message in capsys.readouterr().err


def test_http_transport_reports_failures_and_replays_without_sources(
    tmp_path, http_endpoint, capsys, monkeypatch
):
    url, calls = http_endpoint
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "image.png").write_bytes(PNG)
    write_lines(
        root / "samples.jsonl",
        [
            dataset_row("ready", [f"q{i}" for i in range(5)], image=True),
            dataset_row("reject", ["q0", "q1"]),
            dataset_row("unavailable"),
            dataset_row("timed out"),
            dataset_row("bad json"),
        ],
    )
    report_path, md, predictions = [
        tmp_path / name for name in ("report.json", "report.md", "pred.jsonl")
    ]
    assert (
        main(
            [
                "--url",
                url + "/",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(root),
                "--header",
                "Authorization: Bearer benchmark-secret",
                "--timeout",
                "0.5",
                "--save-predictions",
                str(predictions),
                "--report-json",
                str(report_path),
                "--report-md",
                str(md),
                "--min-accuracy",
                "0.75",
            ]
        )
        == 2
    )
    assert [path for path, _, _ in calls] == ["/health"] + ["/v1/systemone"] * 5
    _, payload, headers = calls[1]
    assert list(payload["questions"]) == [f"q{i}" for i in range(5)]
    assert headers["Content-Type"] == "application/json"
    assert headers["Authorization"] == "Bearer benchmark-secret"

    report = read_json(report_path)
    assert report["schema_version"] == "vllm-jev-eval-v1"
    assert {
        "run",
        "server",
        "dataset",
        "summary",
        "accuracy",
        "calibration",
        "robustness",
        "parity",
        "slices",
        "failures",
        "gates",
    } <= report.keys()
    assert report["parity"] is None
    assert report["server"]["health"] == {
        "http_status": 200,
        "error": None,
        "metadata": None,
    }
    summary = report["summary"]
    assert [
        summary[k]
        for k in (
            "sample_count",
            "question_count",
            "valid_questions",
            "failed_questions",
        )
    ] == [5, 10, 5, 5]
    markdown = md.read_text(encoding="utf-8")
    assert markdown == capsys.readouterr().out
    assert "| 5 | 10 | 5 | 5 | 0.5 | 0.5 |" in markdown
    assert "| All eligible | 10 | 5 | 5 | 0.5 | 1 |" in markdown
    assert report["failures"]["by_reason"] == {
        "http_422": 2,
        "http_5xx": 1,
        "timeout": 1,
        "malformed_response": 1,
    }
    for kind, count in report["failures"]["by_reason"].items():
        assert f"| {kind} | {count} | 1 |" in markdown
    assert not report["gates"][0]["passed"] and "| FAIL |" in markdown

    manifest, *records = read_lines(predictions)
    assert manifest["schema_version"] == report["schema_version"]
    assert manifest["sample_count"] == 5
    assert [r["http_status"] for r in records] == [200, 422, 503, 200, 200]
    assert all(r["elapsed_seconds"] > 0 for r in records)
    assert records[3]["elapsed_seconds"] >= 0.45
    assert [r["request_status"] for r in records] == ["ok"] + ["failed"] * 4
    first = records[0]
    assert first["model"] == "fixture-model"
    assert first["usage"] == {"tokens": 83, "custom": {"cached": 4}}
    assert first["server_metadata"] == {"engine": "test", "device": "cpu"}
    assert len(first["questions"]) == 5
    for record in records:
        for q in record["questions"]:
            assert not (
                {"http_status", "elapsed_seconds", "usage", "server_metadata"}
                & q.keys()
            )
    for artifact in (md, report_path, predictions):
        contents = artifact.read_text(encoding="utf-8")
        assert "benchmark-secret" not in contents
        assert base64.b64encode(PNG).decode() not in contents

    shutil.rmtree(root)

    def forbidden(*args, **kwargs):
        pytest.fail("prediction replay tried to open a live input")

    monkeypatch.setattr("vllm_jev.eval.datasets.load_dataset_samples", forbidden)
    monkeypatch.setattr("vllm_jev.eval.transport.HttpSystemOneTransport", forbidden)
    assert replay(predictions, report_path, "--min-accuracy", "0.75") == 2
    replayed = read_json(report_path)
    assert replayed["run"]["candidate_mode"] == "replay"
    for key in report.keys() - {"run"}:
        assert replayed[key] == report[key]
    assert replay(predictions, report_path, "--noul-threshold", "0.8") == 0
    rescored = read_json(report_path)
    assert rescored["accuracy"]["correct"] == 0
    assert rescored["calibration"] == report["calibration"]
    assert len(calls) == 6


def test_live_comparison_uses_one_selection_and_one_probe_per_side(
    tmp_path, http_endpoint
):
    url, calls = http_endpoint
    (tmp_path / "image.png").write_bytes(PNG)
    data = tmp_path / "data.jsonl"
    write_lines(data, [dataset_row(str(i), image=True) for i in range(6)])
    candidate, reference, report = [tmp_path / name for name in ("c", "r", "report")]
    assert (
        main(
            [
                "--url",
                url + "/left",
                "--reference-url",
                url + "/right",
                "--reference-media-format",
                "clef",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(data),
                "--limit",
                "3",
                "--shuffle",
                "--seed",
                "17",
                "--save-predictions",
                str(candidate),
                "--save-reference-predictions",
                str(reference),
                "--report-json",
                str(report),
                "--max-prob-diff",
                "0",
            ]
        )
        == 0
    )
    assert [p for p, _, _ in calls] == ["/left/health", "/right/health"] + [
        "/left/v1/systemone",
        "/right/v1/systemone",
    ] * 3
    assert "images" not in calls[2][1] and len(calls[3][1]["images"]) == 1
    left_manifest, left = load_predictions(candidate)
    right_manifest, right = load_predictions(reference)
    assert (
        left_manifest["side"] == "candidate" and right_manifest["side"] == "reference"
    )
    expected = list(map(str, range(6)))
    random.Random(17).shuffle(expected)
    assert (
        [r["sample_id"] for r in left]
        == [r["sample_id"] for r in right]
        == expected[:3]
    )
    assert [r["questions"][0]["input_sha256"] for r in left] == [
        r["questions"][0]["input_sha256"] for r in right
    ]
    assert read_json(report)["parity"]["both_valid"] == 3


@pytest.fixture
def run_cli(tmp_path):
    guard = tmp_path / "guard"
    guard.mkdir()
    marker = guard / "started"
    (guard / "sitecustomize.py").write_text(
        textwrap.dedent("""
        import sys
        from pathlib import Path

        blocked = {"torch", "vllm", "transformers", "pyarrow", "PIL", "huggingface_hub",
                   "vllm_jev.radixflow", "vllm_jev.endpoint", "vllm_jev.backend"}

        class Guard:
            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
                    raise SystemExit("forbidden import: " + fullname)

        def offline(event, args):
            if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
                raise SystemExit("forbidden network access: " + event)

        if blocked.intersection(sys.modules):
            raise SystemExit("forbidden preloaded module")
        sys.meta_path.insert(0, Guard())
        sys.addaudithook(offline)
        Path(__file__).with_name("started").touch()
    """),
        encoding="utf-8",
    )

    def run(entrypoint, args):
        if entrypoint == "module":
            command = [sys.executable, "-m", "vllm_jev.eval"]
        else:
            # Source-only checkouts can run the exact console entry function.
            executable = Path(sys.executable).parent / (
                "vllm-jev.exe" if os.name == "nt" else "vllm-jev"
            )
            command = (
                [str(executable)]
                if executable.is_file()
                else [sys.executable, "-c", "from vllm_jev.cli import main; main()"]
            )
        marker.unlink(missing_ok=True)
        result = subprocess.run(
            [*command, *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
            env={
                **os.environ,
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": os.pathsep.join(
                    map(str, (guard, Path(__file__).resolve().parents[1]))
                ),
            },
        )
        assert marker.is_file(), (
            "the interpreter did not install the import/network guard"
        )
        assert "forbidden " not in result.stderr
        return result

    return run


@pytest.mark.parametrize(
    ("entrypoint", "args", "expected"),
    [
        ("console", ["--help"], ("serve", "doctor", "export-kev", "eval")),
        ("module", ["--help"], ("--predictions", "--dataset-dir", "--max-ece")),
        (
            "console",
            ["eval", "--help"],
            ("--predictions", "--reference-url", "--dataset-dir", "--max-prob-diff"),
        ),
        (
            "console",
            ["eval", "--list-datasets"],
            (
                "jev-bench",
                "typed-decisions",
                "leanmcp-jevbench",
                "visual-decision-bench",
                "valen-eval-game",
                "jev-ocr-bench",
                "jsonl",
            ),
        ),
        (
            "module",
            ["--list-datasets"],
            ("Praveenrajus/jev-bench", "local JSONL", "License:"),
        ),
    ],
)
def test_help_and_discovery_without_heavy_imports(run_cli, entrypoint, args, expected):
    result = run_cli(entrypoint, args)
    assert result.returncode == 0, result.stderr
    for token in expected:
        assert token in result.stdout


@pytest.mark.parametrize("entrypoint", ["console", "module"])
@pytest.mark.parametrize(
    ("options", "code"),
    [
        (["--min-accuracy", "1"], 0),
        (["--ece-bins", "0"], 1),
        (["--max-brier", "0"], 2),
    ],
)
def test_cli_exit_contract_in_clean_process(
    tmp_path, run_cli, entrypoint, options, code
):
    path = capture(tmp_path / "predictions", [(sample("same"), {"q0": 0.75})])
    args = ["--predictions", str(path), *options]
    if entrypoint == "console":
        args.insert(0, "eval")
    result = run_cli(entrypoint, args)
    assert result.returncode == code, (result.stdout, result.stderr)
    if code == 1:
        assert "ECE bins" in result.stderr
    else:
        assert ("| FAIL |" if code == 2 else "| PASS |") in result.stdout


def test_invalid_unicode_does_not_break_batch_capture(http_endpoint, tmp_path):
    from vllm_jev.eval.transport import HttpSystemOneTransport

    url, _ = http_endpoint
    cases = [sample("ready"), sample("bad unicode"), sample("ready again")]
    (execution,) = AccuracyEvalRunner(3).run_sides(
        cases, [(HttpSystemOneTransport(url), WireOptions())]
    )
    path = tmp_path / "batch.jsonl"
    manifest = make_manifest("candidate", {"name": "jsonl"}, execution, SCORING)
    save_predictions(path, manifest, execution.results)
    _, rows = load_predictions(path)
    assert [r["request_status"] for r in rows] == ["ok", "failed", "ok"]
    assert rows[1]["request_error"]["kind"] == "malformed_response"


def test_concurrent_mixed_ab_replay(tmp_path):
    class Mixed(Answers):
        def post_systemone(self, payload):
            if int(payload["state"]) % 10 == 0:
                return TransportResponse(http_status=503)
            answers = {"q0": {"type": "noul", "noul": 0.8}}
            return TransportResponse(body={"answers": answers}, http_status=200)

    count = 500
    cases = (sample(str(i)) for i in range(count))
    sides = [(Mixed([]), WireOptions()) for _ in range(2)]
    executions = AccuracyEvalRunner(16).run_sides(cases, sides)
    for side, execution in zip(("candidate", "reference"), executions):
        path = tmp_path / f"{side}.jsonl"
        dataset = {"name": "jsonl"}
        manifest = make_manifest(side, dataset, execution, SCORING)
        save_predictions(path, manifest, execution.results)
        _, rows = load_predictions(path)
        assert rows == execution.results
        assert [r["sample_id"] for r in rows] == [str(i) for i in range(count)]
        assert (
            compute_metrics(rows, dataset)["failures"]["question_count"] == count // 10
        )


def test_json_unicode_pairs_and_nested_keys():
    from vllm_jev.eval.schema import strict_json_loads

    assert strict_json_loads(r'"\ud83d\ude80"') == "🚀"
    assert strict_json_loads(r'"\\ud800"') == r"\ud800"
    with pytest.raises(ValueError):
        strict_json_loads(r'[{"\uD800": 0}]')
