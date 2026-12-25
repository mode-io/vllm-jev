"""System One wire contracts, exercised without a model or an HTTP connection."""

from __future__ import annotations

import base64
import json

import pytest

from vllm_jev.eval import (
    AccuracyEvalRunner,
    EvalSample,
    WireOptions,
    cli,
    load_dataset_samples,
    transport,
)
from vllm_jev.eval.runner import load_predictions
from vllm_jev.eval.schema import (
    MediaAsset,
    normalize_answer,
    prepare_sample,
    serialize_systemone_request,
    strict_json_loads,
    validate_definition,
    validate_target,
)
from vllm_jev.eval.transport import TransportResponse

pytestmark = pytest.mark.usefixtures("eval_offline")

NOUL = {"type": "noul", "instructions": "Is the transcription correct?"}
CHOICE = {
    "type": "choice",
    "instructions": "Pick one.",
    "criteria": {"B": "Bee", "A": "Ay"},
}
SCORE = {
    "type": "score",
    "instructions": "Rate.",
    "criteria": ["low", "middle", "high"],
}
# Two different, valid one-pixel PNGs let assertions distinguish source from render.
BLACK = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
WHITE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5ErkJggg=="
BLACK_URL = "data:image/png;base64," + BLACK
WHITE_URL = "data:image/png;base64," + WHITE
MP4_HEADER = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"


def text_part(content):
    return {"type": "text", "text": content}


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


class RecordingTransport:
    def __init__(self, *, protocol=None, body=None):
        self.protocol = protocol
        self.body = body
        self.posts = []

    def health(self):
        return {"metadata": {"protocol": self.protocol}, "http_status": 200}

    def post_systemone(self, payload):
        # Record the JSON that would travel on the wire, including nested values.
        self.posts.append(json.loads(json.dumps(payload, allow_nan=False)))
        body = self.body
        if body is None:
            body = {
                "answers": {
                    qid: {"type": "noul", "noul": 0.75} for qid in payload["questions"]
                }
            }
        return TransportResponse(body=body, http_status=200, elapsed_seconds=0.01)


def noul_sample(*, state="visible", questions=None, media=()):
    questions = questions or {"decision": NOUL}
    return EvalSample(
        "sample",
        state,
        questions,
        {qid: validate_target(question, True) for qid, question in questions.items()},
        media=list(media),
    )


def execute(sample, *, protocol=None, body=None, **options):
    recorder = RecordingTransport(protocol=protocol, body=body)
    (side,) = AccuracyEvalRunner().run_sides(
        [sample], [(recorder, WireOptions(**options))]
    )
    return recorder.posts, side


@pytest.mark.parametrize("fmt", ["messages", "clef", "jevany"])
@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "list"])
def test_native_media_stays_between_original_text_and_turns(tmp_path, fmt, wrapped):
    source = "source-95.png"
    render = "render-96.png"
    (tmp_path / source).write_bytes(base64.b64decode(BLACK))
    (tmp_path / render).write_bytes(base64.b64decode(WHITE))
    candidate = text_part("候选 OCR text")
    messages = [
        {"role": "system", "content": "Read both."},
        {
            "role": "user",
            "content": [image_part(source), candidate, image_part(render)],
        },
    ]
    state = {"messages": messages} if wrapped else messages
    native = {
        "request": {"state": state, "questions": {"decision": NOUL}},
        "targets": {"decision": {"probabilities": {"true": 1, "false": 0}}},
        # Manifest order must never dictate the order seen by the model.
        "assets": [{"path": render}, {"path": source}],
        "group_id": "hidden-board-id",
        "meta": {
            "record_id": "hidden-item-id",
            "split": "eval",
            "source": "hidden-provenance",
        },
    }
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(native) + "\n", encoding="utf-8")
    (sample,), _ = load_dataset_samples("jsonl", dataset_dir=path)

    posts, side = execute(sample, media_format=fmt)
    expected = {"questions": {"decision": NOUL}}
    if fmt == "messages":
        parts = [image_part(BLACK_URL), candidate, image_part(WHITE_URL)]
        assert side.wire["image_capability"] == "unverified"
    else:
        parts = [text_part("[Image 1]"), candidate, text_part("[Image 2]")]
        if fmt == "clef":
            expected["images"] = [BLACK_URL, WHITE_URL]
        else:
            expected["media"] = [
                {"type": "image", "uri": url} for url in (BLACK_URL, WHITE_URL)
            ]
    turns = [messages[0], {"role": "user", "content": parts}]
    expected["state"] = {"messages": turns} if wrapped or fmt == "messages" else turns
    # Full equality catches leakage of gold, IDs, provenance, and unused carriers.
    assert posts == [expected]
    assert sample.state == state
    assert side.results[0]["request_status"] == "ok"
    assert side.wire["media_format"] == fmt


def test_list_form_chat_discovers_unlisted_media_and_fingerprints_bytes(tmp_path):
    state = [{"role": "user", "content": [text_part("Read."), image_part("page.png")]}]
    row = {"id": "page", "state": state, "questions": {"q": NOUL}, "gold": {"q": True}}
    path = tmp_path / "pages.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (sample,), _ = load_dataset_samples("jsonl", dataset_dir=path)
    assert sample.slice_tags["modality"] == "image"
    assert [asset.reference for asset in sample.media] == ["page.png"]
    image_file = tmp_path / "page.png"
    image_file.write_bytes(base64.b64decode(BLACK))
    posts, side = execute(sample, supports_images=False)
    assert posts == []
    assert side.results[0]["request_error"]["kind"] == "unsupported_modality"

    first = prepare_sample(sample)
    image_file.write_bytes(base64.b64decode(WHITE))
    second = prepare_sample(sample)
    assert first.input_sha256 != second.input_sha256
    assert first.structure_sha256 == second.structure_sha256
    state[0]["content"][1] = image_part(WHITE_URL)
    inline = prepare_sample(noul_sample(state=state, questions={"q": NOUL}))
    assert inline.input_sha256 == second.input_sha256
    assert inline.structure_sha256 == second.structure_sha256


def test_list_form_text_chat_and_nonchat_array_project_for_valen():
    turns = [{"role": "user", "content": "Read."}]
    posts, side = execute(noul_sample(state=turns), protocol="valen")
    assert posts[0]["state"] == {"messages": turns}
    assert side.results[0]["state_projection"] is None
    data = [{"content": [image_part("document.png")]}]
    posts, side = execute(noul_sample(state=data), protocol="valen")
    assert json.loads(posts[0]["state"]) == data
    assert side.results[0]["state_projection"] == "json_text"


@pytest.mark.parametrize(
    "state",
    [
        {"subject": "incident", "messages": ["disk full", "retry failed"]},
        {"messages": 3},
        {"messages": []},
        ["disk full", "retry failed"],
    ],
)
def test_jsonl_nonchat_messages_preserve_structured_data(tmp_path, state):
    row = {"id": "s", "state": state, "questions": {"q": NOUL}, "gold": {"q": True}}
    path = tmp_path / "structured.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    (sample,), _ = load_dataset_samples("jsonl", dataset_dir=path)
    assert sample.media == []
    posts, side = execute(sample, protocol="kev")
    assert posts[0]["state"] == state
    assert side.results[0]["request_status"] == "ok"
    posts, side = execute(sample, protocol="valen")
    assert json.loads(posts[0]["state"]) == state
    assert side.results[0]["state_projection"] == "json_text"


@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "list"])
def test_role_messages_still_validate_malformed_media_parts(wrapped):
    turns = [{"role": "user", "content": [{"type": "image_url"}]}]
    with pytest.raises(ValueError, match="missing URL"):
        prepare_sample(noul_sample(state={"messages": turns} if wrapped else turns))


@pytest.mark.parametrize("embedded", [True, False], ids=["embedded", "detached"])
def test_rsijev_visual_chat_with_sibling_fields_fails_before_reading_media(embedded):
    name = "ticket.png"
    state = {
        "ticket_id": 42,
        "messages": [
            {"role": "user", "content": [image_part(name)] if embedded else "Read."}
        ],
    }
    asset = MediaAsset("image", name, lambda: pytest.fail("read rejected image"))
    posts, side = execute(noul_sample(state=state, media=[asset]), protocol="rsijev")
    assert posts == []
    (record,) = side.results
    assert record["request_error"]["kind"] == "unsupported_schema"
    assert record["questions"][0]["input_sha256"] is None


def test_detached_image_preserves_structured_state_once():
    state = {"message": "街道", "attributes": [42, {"verified": True}]}
    asset = MediaAsset("image", "x.png", base64.b64decode(BLACK))
    posts, _ = execute(noul_sample(state=state, media=[asset]), protocol="valen")
    (payload,) = posts
    (message,) = payload["state"]["messages"]
    text, image = message["content"]
    assert set(payload) == {"questions", "state"}
    assert message["role"] == "user" and text["type"] == "text"
    assert json.loads(text["text"]) == state
    assert image == image_part(BLACK_URL)


@pytest.mark.parametrize(
    ("kind", "source", "message"),
    [
        ("image", "data:image/jpeg;base64," + BLACK, "MIME"),
        ("image", "data:image/png;base64,!", "base64"),
        ("image", b"invalid image", "unrecognized"),
        ("video", b"invalid MP4", "unrecognized"),
    ],
)
def test_invalid_media_is_rejected_before_post(kind, source, message):
    sample = noul_sample(media=[MediaAsset(kind, "asset", source)])
    posts, side = execute(sample, video_capable=True)
    assert posts == []
    error = side.results[0]["request_error"]
    assert error["kind"] == "invalid_media" and message in error["message"]


@pytest.mark.parametrize(("kind", "mib"), [("image", 8), ("video", 16)])
def test_media_size_limit_applies_to_bytes_on_disk(tmp_path, kind, mib):
    path = tmp_path / "asset"
    with path.open("wb") as stream:
        stream.write(base64.b64decode(BLACK) if kind == "image" else MP4_HEADER)
        stream.truncate(mib * 1024**2 + 1)
    posts, side = execute(
        noul_sample(media=[MediaAsset(kind, "asset", path)]), video_capable=True
    )
    assert posts == []
    error = side.results[0]["request_error"]
    assert error["kind"] == "invalid_media" and "byte limit" in error["message"]


@pytest.mark.parametrize(
    ("fmt", "protocol", "attest"),
    [
        ("messages", "valen", False),
        ("messages", None, True),
        ("clef", "clef", False),
        ("clef", None, False),
    ],
)
@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "list"])
def test_video_posts_original_mp4_and_requests_16_frames(
    fmt, protocol, attest, wrapped
):
    asset = MediaAsset("video", "clip.mp4", MP4_HEADER, num_frames=16)
    clip = {"type": "video_url", "video_url": {"url": "clip.mp4"}}
    messages = [{"role": "user", "content": [text_part("watch"), clip]}]
    state = {"messages": messages} if wrapped else messages
    sample = noul_sample(state=state, media=[asset])
    posts, side = execute(
        sample, media_format=fmt, protocol=protocol, video_capable=attest
    )
    video = {
        "url": "data:video/mp4;base64," + base64.b64encode(MP4_HEADER).decode(),
        "num_frames": 16,
    }
    if fmt == "messages":
        part = {"type": "video_url", "video_url": video}
        carrier = {}
    else:
        part = text_part("[Video 1]")
        carrier = {"videos": [video]}
    turns = [{"role": "user", "content": [text_part("watch"), part]}]
    assert posts == [
        {
            "state": {"messages": turns} if wrapped or fmt == "messages" else turns,
            "questions": {"decision": NOUL},
            **carrier,
        }
    ]
    assert side.results[0]["media_provenance"][0]["num_frames"] == 16
    assert side.results[0]["server_metadata"] is None


@pytest.mark.parametrize(
    ("health", "fmt", "attest", "flags", "allowed"),
    [
        (
            {"supports_images": False, "supports_video": True},
            "messages",
            False,
            (False, True),
            (False, True),
        ),
        (
            {"protocol": "valen", "supports_images": True, "supports_video": False},
            "messages",
            True,
            (True, False),
            (True, False),
        ),
        (
            {"capabilities": {"input_modalities": ["video"]}},
            "clef",
            False,
            (False, True),
            (False, True),
        ),
        ({"supports_video": True}, "messages", False, (None, True), (True, True)),
        ({"supports_images": False}, "messages", False, (False, None), (False, False)),
    ],
)
def test_independent_health_capabilities_gate_only_the_declared_modalities(
    health, fmt, attest, flags, allowed
):
    recorder = RecordingTransport()
    recorder.health = lambda: {"metadata": health}
    samples = [
        noul_sample(media=[MediaAsset("image", "image.png", base64.b64decode(BLACK))]),
        noul_sample(media=[MediaAsset("video", "video.mp4", MP4_HEADER)]),
    ]
    (side,) = AccuracyEvalRunner().run_sides(
        samples, [(recorder, WireOptions(media_format=fmt, video_capable=attest))]
    )
    assert (side.server["supports_images"], side.server["supports_video"]) == flags
    assert len(recorder.posts) == sum(allowed)
    for result, supported in zip(side.results, allowed):
        if supported:
            assert result["request_status"] == "ok"
        else:
            assert result["request_error"]["kind"] == "unsupported_modality"
            assert result["http_status"] is None
    if flags[0] is None:
        assert side.wire["image_capability"] == "unverified"


@pytest.mark.parametrize(
    ("fmt", "protocol", "attest", "kinds", "qids", "reason"),
    [
        ("messages", None, False, ["video"], ["q0", "q1"], "unsupported_modality"),
        (
            "messages",
            "valen-decision",
            True,
            ["video"],
            ["q0", "q1"],
            "unsupported_modality",
        ),
        ("messages", "v-jev", True, ["video"], ["q0"], "unsupported_modality"),
        ("messages", "rsi-jev-vision", True, ["video"], ["q0"], "unsupported_modality"),
        ("messages", "text-only", True, ["image"], ["q0"], "unsupported_modality"),
        ("messages", "valen", True, ["image", "video"], ["q0"], "unsupported_modality"),
        ("clef", "valen", True, ["video"], ["q0"], "unsupported_modality"),
        ("jevany", "jevany", True, ["video"], ["q0"], "unsupported_modality"),
        ("jevany", None, False, ["image"] * 3, ["q0"], "unsupported_modality"),
        ("jevany", None, False, ["image"], ["q0", "q1"], "unsupported_schema"),
        ("jevany", None, False, [], ["q0", "q1"], "unsupported_schema"),
    ],
)
def test_unsupported_request_fails_every_question_before_post(
    fmt, protocol, attest, kinds, qids, reason
):
    assets = [
        MediaAsset(
            kind, str(i), MP4_HEADER if kind == "video" else base64.b64decode(BLACK)
        )
        for i, kind in enumerate(kinds)
    ]
    sample = noul_sample(questions=dict.fromkeys(qids, NOUL), media=assets)
    posts, side = execute(
        sample, media_format=fmt, protocol=protocol, video_capable=attest
    )
    assert posts == []
    (record,) = side.results
    assert record["request_status"] == "failed"
    assert record["http_status"] is record["elapsed_seconds"] is None
    assert [q["question_id"] for q in record["questions"]] == qids
    assert all(
        q["prediction"] is None and q["error"]["kind"] == reason
        for q in record["questions"]
    )


@pytest.mark.parametrize("kind", ["choice", "score"])
@pytest.mark.parametrize("count", [255, 256])
def test_jevany_candidate_limit_preserves_the_complete_domain(kind, count):
    labels = [str(i) for i in range(count)]
    definition = {
        "type": kind,
        "instructions": "Pick one.",
        "criteria": {key: f"Item {key}" for key in labels}
        if kind == "choice"
        else labels,
    }
    sample = EvalSample(
        "large", "visible", {"q": definition}, {"q": validate_target(definition, "0")}
    )
    answer = {"type": kind, "probabilities": {key: int(key == "0") for key in labels}}
    posts, side = execute(
        sample, media_format="jevany", body={"answers": {"q": answer}}
    )
    if count == 255:
        assert posts == [{"state": "visible", "questions": {"q": definition}}]
        assert side.results[0]["request_status"] == "ok"
    else:
        assert posts == []
        assert side.results[0]["request_error"]["kind"] == "unsupported_schema"


@pytest.mark.parametrize("count", [11, 16, 17])
def test_native_jevk5_score_limit(count):
    definition = {**SCORE, "criteria": [f"Level {i}" for i in range(count)]}
    sample = EvalSample(
        "scale", "visible", {"q": definition}, {"q": validate_target(definition, 0)}
    )
    vector = {str(i): int(i == 0) for i in range(count)}
    body = {"answers": {"q": {"type": "score", "probabilities": vector}}}
    posts, side = execute(sample, protocol="jevk5", body=body)
    if count <= 16:
        assert posts == [{"state": "visible", "questions": {"q": definition}}]
        assert side.results[0]["request_status"] == "ok"
    else:
        assert posts == []
        assert side.results[0]["request_error"]["kind"] == "unsupported_schema"


@pytest.mark.parametrize("protocol", ["rsijev_xattn_v1", "rsijev_text"])
@pytest.mark.parametrize(
    "questions",
    [
        {},
        {str(i): NOUL for i in range(65)},
        {"q": {**CHOICE, "criteria": {"a": "Only option"}}},
    ],
    ids=["empty", "65-questions", "one-choice"],
)
def test_rsijev_rejects_question_limits_before_media_io(protocol, questions):
    image = MediaAsset("image", "img.png", lambda: pytest.fail("read rejected image"))
    targets = {
        qid: validate_target(q, True if q["type"] == "noul" else "a")
        for qid, q in questions.items()
    }
    sample = EvalSample("limits", "State", questions, targets, media=[image])
    posts, side = execute(sample, protocol=protocol)
    assert posts == []
    (record,) = side.results
    assert record["request_status"] == "failed"
    assert record["request_error"]["kind"] == "unsupported_schema"


@pytest.mark.parametrize("protocol", ["rsijev_xattn_v1", "rsijev_text"])
def test_rsijev_leaves_checkpoint_specific_limits_to_server(protocol):
    labels = [str(i) for i in range(256)]
    questions = {
        **{str(i): NOUL for i in range(62)},
        "choice": {**CHOICE, "criteria": dict.fromkeys(labels, "Option")},
        "score": {**SCORE, "criteria": labels},
    }
    sample = EvalSample("limits", "State", questions, {})
    assert serialize_systemone_request(sample, WireOptions(protocol=protocol)) == {
        "state": "State",
        "questions": questions,
    }


def test_rsijev_rejects_one_score_level_before_media_io():
    image = MediaAsset("image", "img.png", lambda: pytest.fail("read rejected image"))
    questions = {"q": {**SCORE, "criteria": ["only level"]}}
    sample = EvalSample("limits", "State", questions, {}, media=[image])
    with pytest.raises(ValueError, match="at least two"):
        serialize_systemone_request(sample, WireOptions(protocol="rsijev"))


@pytest.mark.parametrize(
    ("protocol", "rubrics", "strip", "success"),
    [
        ("valen", {"false": "Reject.", "true": "Accept."}, False, False),
        ("valen", {"true": "Accept."}, True, True),
        ("valen-decision", {"false": "Reject.", "true": "Accept."}, False, True),
        ("valen-decision", {"true": "Accept."}, False, False),
    ],
)
def test_protocol_noul_rubrics(protocol, rubrics, strip, success):
    original = {**NOUL, "criteria": rubrics}
    sample = noul_sample(questions={"q": original})
    posts, side = execute(sample, protocol=protocol, strip_noul_criteria=strip)
    if success:
        assert side.results[0]["request_status"] == "ok"
        assert posts[0]["questions"]["q"] == (
            {**NOUL, "instructions": NOUL["instructions"] + "\ntrue: Accept."}
            if strip
            else original
        )
    else:
        assert posts == []
        assert side.results[0]["request_error"]["kind"] == "unsupported_schema"
    assert sample.questions["q"] == {**NOUL, "criteria": rubrics}


@pytest.mark.parametrize("strip", [False, True])
def test_cli_noul_rubrics_and_request_overrides(tmp_path, monkeypatch, strip):
    rubrics = {"false": "Reject.", "true": "Accept."}
    questions = {"q0": {**NOUL, "criteria": rubrics}, "q1": NOUL}
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "s",
                "state": "Read.",
                "questions": questions,
                "gold": {"q0": False, "q1": True},
            }
        ),
        encoding="utf-8",
    )
    recorder = RecordingTransport()
    monkeypatch.setattr(
        transport, "HttpSystemOneTransport", lambda *args, **kw: recorder
    )
    extra = {
        "model": "model-id",
        "cache_salt": "salt-value",
        "nested": {"request": [123]},
    }
    report = tmp_path / "report.json"
    args = [
        "--url",
        "http://test.invalid",
        "--dataset",
        "jsonl",
        "--dataset-dir",
        str(path),
        "--extra-body",
        json.dumps(extra),
        "--report-json",
        str(report),
    ]
    if strip:
        args.append("--strip-noul-criteria")
    assert cli.main(args) == 0
    expected = dict(questions)
    if strip:
        expected["q0"] = {
            **NOUL,
            "instructions": NOUL["instructions"] + "\ntrue: Accept.\nfalse: Reject.",
        }
    assert recorder.posts == [{"state": "Read.", "questions": expected, **extra}]
    wire = json.loads(report.read_text(encoding="utf-8"))["run"]["wire"]
    assert wire["strip_noul_criteria"] is strip
    assert wire["extra_body"] == {**extra, "cache_salt": "[redacted]"}


def test_score_isolation_survives_request_capture_replay_and_fingerprints(
    tmp_path, monkeypatch
):
    definitions = [SCORE, {**SCORE, "isolated": False}, {**SCORE, "isolated": True}]
    path = tmp_path / "scores.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": str(i),
                    "state": "Rate this.",
                    "questions": {"q": definition},
                    "gold": {"q": 1},
                }
            )
            for i, definition in enumerate(definitions)
        ),
        encoding="utf-8",
    )
    answer = {"type": "score", "probabilities": {"0": 0, "1": 1, "2": 0}}
    recorder = RecordingTransport(protocol="decider", body={"answers": {"q": answer}})
    monkeypatch.setattr(transport, "HttpSystemOneTransport", lambda *a, **kw: recorder)
    capture = tmp_path / "predictions.jsonl"
    assert (
        cli.main(
            [
                "--url",
                "http://test.invalid",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(path),
                "--save-predictions",
                str(capture),
            ]
        )
        == 0
    )
    assert [post["questions"]["q"] for post in recorder.posts] == definitions
    _, records = load_predictions(capture)
    questions = [record["questions"][0] for record in records]
    assert [q["definition"] for q in questions] == definitions
    for field in ("input_sha256", "structure_sha256"):
        assert len({q[field] for q in questions}) == len(definitions)


@pytest.mark.parametrize(
    ("question", "value", "message"),
    [
        (SCORE, "false", "isolated must be boolean"),
        (SCORE, 1, "isolated must be boolean"),
        (SCORE, None, "isolated must be boolean"),
        (CHOICE, False, "isolated applies only to score"),
        (NOUL, True, "isolated applies only to score"),
    ],
)
def test_invalid_isolated_field_is_rejected(question, value, message):
    with pytest.raises(ValueError, match=message):
        validate_definition({**question, "isolated": value})


@pytest.mark.parametrize(
    "extra",
    [
        json.dumps({key: {}})
        for key in ("state", "questions", "images", "videos", "media")
    ]
    + ["[1]", '{"x":NaN}', '{"x":1e999}'],
)
def test_cli_rejects_reserved_and_invalid_extra_body_before_live_io(
    monkeypatch, capsys, extra
):
    def unexpected_transport(*args, **kwargs):
        pytest.fail("opened a transport with invalid --extra-body")

    monkeypatch.setattr(transport, "HttpSystemOneTransport", unexpected_transport)
    assert (
        cli.main(
            [
                "--url",
                "http://test.invalid",
                "--dataset",
                "jev-bench",
                "--extra-body",
                extra,
            ]
        )
        == 1
    )
    stderr = capsys.readouterr().err
    assert "extra-body" in stderr or "finite" in stderr


@pytest.mark.parametrize(
    "definition",
    [
        {**CHOICE, "criteria": {"a": None}},
        {**CHOICE, "criteria": {"a": "   "}},
        {**CHOICE, "criteria": {" ": "label"}},
        {**SCORE, "criteria": ["low", ""]},
        {**NOUL, "criteria": {"true": " "}},
        {**NOUL, "instructions": "\t"},
    ],
)
def test_strict_question_descriptions_are_dataset_errors(tmp_path, definition):
    path = tmp_path / "examples.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "s",
                "state": "Read.",
                "questions": {"q0": definition},
                "gold": {"q0": True},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"examples\.jsonl:1: question q0: .*(nonblank|rubrics)"
    ):
        load_dataset_samples("jsonl", dataset_dir=path)


@pytest.mark.parametrize(
    ("probabilities", "legend"),
    [
        ({"2": 0.8, "0": 0.05, "1": 0.15}, None),
        (
            {"middle": 0.15, "high": 0.8, "low": 0.05},
            {"middle": "middle", "high": "high", "low": "low"},
        ),
        ({"x": 0.15, "y": 0.8, "z": 0.05}, {"x": "middle", "y": "high", "z": "low"}),
        (
            {"0": 0.05, "1": 0.15, "2": 0.8},
            {"0": "0: low", "1": "1: middle", "2": "2: high"},
        ),
        ({"1": 0.15, "2": 0.8, "0": 0.05}, ["low", "middle", "high"]),
        ({"0": 0.05, "1": 0.15, "2": 0.8}, {"0": "low", "1": "middle", "2": "high"}),
        ({"0": 0.05, "1": 0.15, "2": 0.8}, {"0": "bad", "1": "so-so", "2": "good"}),
        (
            {"0": 0.05, "1": 0.15, "2": 0.8},
            {"0": "0: bad", "1": "1: fair", "2": "2: good"},
        ),
    ],
    ids=[
        "indices",
        "descriptions",
        "mapped-legend",
        "decorated",
        "list-legend",
        "aligned-bijection",
        "display-only",
        "decorated-display-only",
    ],
)
def test_score_vectors_follow_original_level_order(probabilities, legend):
    answer = {
        "type": "score",
        "probabilities": probabilities,
        "score": 0,
        "confidence": 0.001,
    }
    if legend is not None:
        answer["legend"] = legend
    pred = normalize_answer(SCORE, answer)
    assert list(pred["probabilities"].items()) == [("0", 0.05), ("1", 0.15), ("2", 0.8)]


@pytest.mark.parametrize(
    "legend",
    [
        {"1": "low", "0": "high"},
        ["high", "low"],
        {"1": "1: low", "0": "0: high"},
        ["0: high", "1: low"],
    ],
)
def test_indexed_score_rejects_bijective_legend_in_conflicting_order(legend):
    answer = {
        "type": "score",
        "probabilities": {"0": 0.25, "1": 0.75},
        "legend": legend,
    }
    with pytest.raises(ValueError, match="legend conflicts with criterion indices"):
        normalize_answer({**SCORE, "criteria": ["low", "high"]}, answer)


@pytest.mark.parametrize(
    ("legend", "protocol", "expected"),
    [
        (None, None, None),
        (["1", "0"], None, [0.8, 0.2]),
        ({"0": "1", "1": "0"}, None, [0.8, 0.2]),
        ({"0": "0", "1": "1"}, None, [0.2, 0.8]),
        ({"0": "0: 1", "1": "1: 0"}, None, [0.8, 0.2]),
        (None, "tiny-jev", [0.2, 0.8]),
        (None, "drex", [0.8, 0.2]),
        ({"0": "0", "1": "1"}, "drex", None),
    ],
)
def test_numeric_level_names_require_consistent_evidence(legend, protocol, expected):
    definition = {**SCORE, "criteria": ["1", "0"]}
    answer = {"type": "score", "probabilities": {"0": 0.8, "1": 0.2}, "legend": legend}
    if expected is None:
        with pytest.raises(ValueError, match="ambiguous"):
            normalize_answer(definition, answer, protocol)
    else:
        assert (
            list(
                normalize_answer(definition, answer, protocol)["probabilities"].values()
            )
            == expected
        )


def test_four_decimal_response_normalizes_once_and_target_uses_tighter_tolerance():
    rounded = {"2": 0.3333, "0": 0.3333, "1": 0.3333}
    prediction = normalize_answer(SCORE, {"type": "score", "probabilities": rounded})
    assert prediction["raw_mass"] == pytest.approx(0.9999)
    assert prediction["probabilities"] == pytest.approx(dict.fromkeys(rounded, 1 / 3))
    with pytest.raises(ValueError, match="sum to one"):
        validate_target(
            SCORE, {"probabilities": rounded, "target_origin": "teacher_soft"}
        )


@pytest.mark.parametrize(
    ("p", "declared", "expected"),
    [
        ({"A": 0.5, "B": 0.5}, None, "B"),  # First maximum in request order.
        ({"B": 0.50000004, "A": 0.49999996}, "A", "A"),
        ({"B": 0.500001, "A": 0.499999}, "A", None),
    ],
)
def test_choice_tie_handling_uses_raw_probabilities(p, declared, expected):
    answer = {"type": "choice", "probabilities": p}
    if declared is not None:
        answer["choice"] = declared
    if expected is None:
        with pytest.raises(ValueError, match="choice conflicts"):
            normalize_answer(CHOICE, answer)
    else:
        assert normalize_answer(CHOICE, answer)["choice"] == expected


@pytest.mark.parametrize(
    ("definition", "answer"),
    [
        (CHOICE, {"type": "choice", "probabilities": {"A": 1}}),
        (CHOICE, {"type": "choice", "probabilities": {"A": 1, "B": 0, "extra": 0}}),
        (CHOICE, {"type": "noul", "noul": 1}),
        (
            CHOICE,
            {"type": "choice", "choice": "absent", "probabilities": {"B": 1, "A": 0}},
        ),
        (CHOICE, {"type": "choice", "probabilities": {"A": -0.1, "B": 1.1}}),
        (SCORE, {"type": "score", "score": 1}),
        (SCORE, {"type": "score", "probabilities": [0, 1, 0]}),
        (SCORE, {"type": "score", "probabilities": {"0": 0, "1": 0, "2": 0}}),
        (
            SCORE,
            {"type": "score", "probabilities": {"0": 0.3332, "1": 0.3333, "2": 0.3333}},
        ),
        (NOUL, {"type": "noul", "noul": True}),
        (NOUL, {"type": "noul", "noul": "1"}),
        (NOUL, {"type": "noul", "noul": float("nan")}),
        (NOUL, {"type": "noul", "noul": float("inf")}),
        (NOUL, {"type": "noul", "probabilities": {"true": 1, "false": 0}}),
    ],
)
def test_malformed_answer_is_rejected(definition, answer):
    with pytest.raises(ValueError):
        normalize_answer(definition, answer)


def test_partial_response_keeps_valid_siblings_and_ignores_extra_question():
    sample = noul_sample(questions=dict.fromkeys(["valid", "absent", "invalid"], NOUL))
    good = {"type": "noul", "noul": 0.875}
    answers = {"invalid": {"type": "score"}, "extra": good, "valid": good}
    posts, side = execute(sample, body={"answers": answers})
    assert len(posts) == 1 and list(posts[0]["questions"]) == [
        "valid",
        "absent",
        "invalid",
    ]
    (record,) = side.results
    assert record["request_status"] == "partial"
    valid, absent, invalid = record["questions"]
    assert [q["question_id"] for q in record["questions"]] == [
        "valid",
        "absent",
        "invalid",
    ]
    assert valid["error"] is None
    assert valid["prediction"]["probabilities"] == {"false": 0.125, "true": 0.875}
    assert absent["prediction"] is invalid["prediction"] is None
    assert absent["error"]["kind"] == "missing_answer"
    assert invalid["error"]["kind"] == "invalid_answer"


@pytest.mark.parametrize(
    "response",
    [
        '{"answers":{"q":{},"q":{}}}',
        '{"answers":{"q":{"probabilities":{"0":0.2,"1":0.8,"1":0.1}}}}',
    ],
)
def test_duplicate_answer_and_class_keys_are_rejected_before_decoding(response):
    with pytest.raises(ValueError, match="duplicate JSON key"):
        strict_json_loads(response)


@pytest.mark.parametrize("body", [{}, [], {"answers": []}])
def test_malformed_envelope_fails_the_complete_request(body):
    posts, side = execute(
        noul_sample(questions=dict.fromkeys(["a", "b"], NOUL)), body=body
    )
    assert len(posts) == 1
    (record,) = side.results
    assert record["request_status"] == "failed"
    assert [q["error"]["kind"] for q in record["questions"]] == [
        "malformed_response"
    ] * 2
