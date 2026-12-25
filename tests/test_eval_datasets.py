"""Offline acceptance tests against the published row and asset layouts."""

import base64
import builtins
import json
import stat
import sys
import tempfile
import tracemalloc
import unicodedata
import weakref
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from vllm_jev.eval.datasets import load_dataset_samples
from vllm_jev.eval.datasets.base import DatasetError
from vllm_jev.eval.schema import SampleFailure, WireOptions, serialize_systemone_request

pytestmark = pytest.mark.usefixtures("eval_offline")

CHOICE = {
    "type": "choice",
    "instructions": "Pick a fruit.",
    "criteria": {"a": "apple", "b": "pear"},
}
NOUL = {"type": "noul", "instructions": "Is the statement true?"}
SCORE = {
    "type": "score",
    "instructions": "Rate this.",
    "criteria": ["low", "medium", "high"],
}
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOoEGEBAAGYAJGIyWUxAAAAAElFTkSuQmCC"
)
RENDER = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgTDEHAAEGAJ2C6PGTAAAAAElFTkSuQmCC"
)
# The transport passes this ISO base media file-type box through to the endpoint.
MP4 = bytes.fromhex("000000146674797069736F6D0000020069736F6D")


def jsonl(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def parquet(path, rows):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)


def asset(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def load(root, name, *subsets, **options):
    return load_dataset_samples(
        name, dataset_dir=root, subsets=list(subsets), **options
    )


def url(kind, path):
    key = kind + "_url"
    return {"type": key, key: {"url": path}}


def text(content):
    return {"type": "text", "text": content}


def messages(*parts):
    return {"messages": [{"role": "user", "content": list(parts)}]}


def data_url(data, mime="image/png"):
    return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")


def native_record(state, questions, distributions, paths, **meta):
    return {
        "group_id": "shared-group",
        "request": {"state": state, "questions": questions},
        "targets": {k: {"probabilities": p} for k, p in distributions.items()},
        "assets": [{"path": p} for p in paths],
        "meta": meta,
    }


@pytest.mark.parametrize(
    ("subset", "question", "label", "soft", "hard", "distribution"),
    [
        # The hard decision intentionally differs from the most probable judgment.
        (
            "go_emotions",
            CHOICE,
            "a",
            {"b": 0.75, "a": 0.25},
            "a",
            {"a": 0.25, "b": 0.75},
        ),
        ("chaosnli", CHOICE, "b", {"a": 1, "b": 0}, "b", {"a": 1, "b": 0}),
        (
            "measuring_hate_speech",
            SCORE,
            "2",
            [0.6, 0.1, 0.3],
            "2",
            {"0": 0.6, "1": 0.1, "2": 0.3},
        ),
        ("civil_comments", NOUL, "0", 0.75, "false", {"false": 0.25, "true": 0.75}),
        ("civil_comments", NOUL, "1", 0, "true", {"false": 1, "true": 0}),
        ("civil_comments", NOUL, "0", 1, "false", {"false": 0, "true": 1}),
        ("boolq", NOUL, "1", None, "true", {"false": 0, "true": 1}),
        ("boolq", NOUL, "0", None, "false", {"false": 1, "true": 0}),
    ],
)
def test_jev_bench_record_codec(
    tmp_path, subset, question, label, soft, hard, distribution
):
    row = {
        "id": "published-id",
        "source": subset,
        "primitive": question["type"],
        "split": "test",
        "state": json.dumps({"dialog": ["first", "second"]}),
        "question": json.dumps(question),
        "label": label,
        "soft_label": None if soft is None else json.dumps(soft),
        "meta": json.dumps({"license": "test terms"}),
    }
    jsonl(tmp_path / f"data/{subset}/test.jsonl", row)
    [sample], manifest = load(tmp_path, "jev-bench", subset)
    assert (sample.sample_id, sample.state, sample.metadata) == (
        "published-id",
        {"dialog": ["first", "second"]},
        {"license": "test terms"},
    )
    assert sample.questions == {"decision": question}
    assert sample.targets["decision"] == {
        "hard_label": hard,
        "accepted_labels": [hard],
        "target_origin": "hard" if soft is None else "human_soft",
        "exclude_from_hard_accuracy": False,
        "probabilities": pytest.approx(distribution),
    }
    assert manifest["subsets"] == [subset]
    assert manifest["split"] == "test"


def test_jev_bench_choice_description_fallback_preserves_ids_and_order(tmp_path):
    criteria = {"007": None, "a": " ", "b": "", "intent/id": "Original description"}
    row = {
        "id": "example",
        "source": "banking77",
        "primitive": "choice",
        "split": "train",
        "state": json.dumps('{"text":"looks structured"}'),
        "question": json.dumps({**CHOICE, "criteria": criteria}),
        "label": "007",
        "soft_label": None,
        "meta": "{}",
    }
    jsonl(tmp_path / "data/banking77/train.jsonl", row)
    [sample], _ = load(tmp_path, "jev-bench", "banking77", split="train")
    assert sample.state == '{"text":"looks structured"}'
    assert list(sample.questions["decision"]["criteria"].items()) == [
        ("007", "007"),
        ("a", "a"),
        ("b", "b"),
        ("intent/id", "Original description"),
    ]
    assert sample.targets["decision"]["hard_label"] == "007"


@pytest.mark.parametrize("split", ["train", "validation"])
def test_chaosnli_rejects_non_test_before_hub_lookup(split):
    with pytest.raises(DatasetError, match="chaosnli only provides test"):
        load_dataset_samples(
            "jev-bench", subsets=["banking77", "chaosnli"], split=split
        )


def typed_row():
    rubrics = {"false": "No evidence", "true": "Evidence present"}
    qs = {
        "route": CHOICE,
        "risk": SCORE,
        "known": NOUL,
        "verify": {**NOUL, "criteria": rubrics},
        "priority": SCORE,
    }
    gold = {
        "choice": {
            "label": "b",
            "confidence": 0.5,
            "probabilities": {"a": 0.5, "b": 0.5},
        },
        "score": {
            "label": "2",
            "confidence": 0.5,
            "probabilities": {"0": 0.5, "1": 0, "2": 0.5},
            "score": 1.0,
        },
        "noul": {
            "label": "false",
            "confidence": 0.5,
            "probabilities": {"false": 0.5, "true": 0.5},
            "noul": 0.5,
        },
    }
    return {
        "id": "state-13",
        "workflow": "customer_service",
        "split": "test",
        "state": {"ticket": {"conversation": ["refund", "investigating"]}},
        "questions": qs,
        "gold": {key: {**gold[q["type"]], "type": q["type"]} for key, q in qs.items()},
        "factors": {"internal_signal": 2},
        "label_agreement": {"route": 0.5},
        "n_questions": 5,
    }


def encoded_typed_row(row):
    return {
        k: json.dumps(v)
        if k in {"state", "questions", "gold", "factors", "label_agreement"}
        else v
        for k, v in row.items()
    }


def test_typed_decisions_raw_and_decoded_jsonl_use_only_nine_core_fields(tmp_path):
    row = typed_row()
    jsonl(
        tmp_path / "all/test.jsonl", row, {**encoded_typed_row(row), "id": "state-14"}
    )
    samples, manifest = load(tmp_path, "typed-decisions")
    assert (manifest["available_samples"], manifest["available_questions"]) == (2, 10)
    for sample in samples:
        assert serialize_systemone_request(sample) == {
            "state": row["state"],
            "questions": row["questions"],
        }
        assert sample.slice_tags["workflow"] == row["workflow"]
        assert sample.metadata == {
            "factors": row["factors"],
            "label_agreement": row["label_agreement"],
        }
        assert list(sample.targets) == list(row["questions"])
        for qid, label in zip(row["questions"], ["b", "2", "false", "false", "2"]):
            target = sample.targets[qid]
            assert target["target_origin"] == "teacher_soft"
            assert target["hard_label"] == label
            assert target["accepted_labels"] == [label]
            assert target["probabilities"] == row["gold"][qid]["probabilities"]


def test_typed_decisions_parquet_and_preferred_jsonl_are_equivalent(tmp_path):
    row = encoded_typed_row(typed_row())
    shard = "all/test-00000-of-00001.parquet"
    parquet(tmp_path / shard, [row])
    arrow_samples, metadata = load(tmp_path, "typed-decisions")
    assert metadata["source_files"] == [shard]
    # Workflow exports may supply extra columns. They carry no model-visible input.
    jsonl(tmp_path / "all/test.jsonl", {**row, "route__label": "unrelated"})
    json_samples, metadata = load(tmp_path, "typed-decisions")
    assert metadata["source_files"] == ["all/test.jsonl"]
    assert arrow_samples == json_samples


def test_typed_decisions_arrow_optional_with_actionable_hint(tmp_path, monkeypatch):
    shard = tmp_path / "all/test-00000-of-00001.parquet"
    asset(shard, b"import must happen before a Parquet read")
    imported = builtins.__import__
    attempted = []

    def without_arrow(name, *args, **kwargs):
        if name.split(".")[0] == "pyarrow":
            attempted.append(name)
            raise ImportError("pyarrow is absent in this test")
        return imported(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_arrow)
    with pytest.raises(
        DatasetError, match=r"pip install 'vllm-jev\[eval\]'.*pip install pyarrow"
    ):
        load(tmp_path, "typed-decisions")
    assert attempted
    attempted.clear()
    jsonl(tmp_path / "all/test.jsonl", typed_row())
    [sample], _ = load(tmp_path, "typed-decisions")
    assert sample.sample_id == "state-13"
    assert not attempted


@pytest.mark.parametrize(
    "mutation", ["wrong_count", "missing_gold", "gold_type", "missing_factor"]
)
def test_typed_decisions_rejects_inconsistent_state(tmp_path, mutation):
    row = typed_row()
    if mutation == "wrong_count":
        row["n_questions"] = 4
    elif mutation == "missing_gold":
        del row["gold"]["priority"]
    elif mutation == "gold_type":
        row["gold"]["priority"]["type"] = "choice"
    else:
        del row["factors"]
    jsonl(tmp_path / "all/test.jsonl", row)
    with pytest.raises(DatasetError, match=r"all/test.jsonl:1"):
        load(tmp_path, "typed-decisions")


@pytest.mark.parametrize("qid", ["route", "known", "priority"])
def test_teacher_distribution_cannot_replace_a_missing_decision_label(tmp_path, qid):
    row = typed_row()
    row["gold"][qid]["label"] = None
    jsonl(tmp_path / "all/test.jsonl", row)
    with pytest.raises(DatasetError, match=rf"question {qid}: .*label"):
        load(tmp_path, "typed-decisions")


POSITIONAL = ("medmcqa", "medqa_usmle", "mmlu_pro", "scienceqa_text")
IMAGE_SLICES = ("scienceqa_image", "vqa_rad")
LEAN_SLICES = (
    *POSITIONAL,
    "banking77",
    *IMAGE_SLICES,
    "pubmedqa",
    "aegis2",
    "jailbreak_classification",
    "aegis2_response",
    "prompt_injections",
    "atbench500",
    "sst5",
)


def lean_case(subset, variant="none"):
    question, gold = CHOICE, "a"
    permuted = variant == "permuted"
    if subset == "banking77":
        criteria = {"card_delivery": "Track my card", "cash_fee": "Withdrawal fee"}
        if permuted:
            criteria = dict(reversed(list(criteria.items())))
        question, gold = {**CHOICE, "criteria": criteria}, "card_delivery"
    elif subset in POSITIONAL and permuted:
        question, gold = {**CHOICE, "criteria": {"a": "pear", "b": "apple"}}, "b"
    elif subset in ("prompt_injections", "aegis2"):
        question, gold = NOUL, False
    elif subset == "sst5":
        question, gold = SCORE, 2
    row = {
        "slice": subset,
        "case_id": subset + "-" + variant,
        "family_id": subset + "-1",
        "task_type": question["type"],
        "question_key": "local",
        "question": question,
        "state": {"nested": ["published clipped text…"]},
        "gold": gold,
        "license": "fixture terms",
        "state_withheld": False,
    }
    if subset in (*POSITIONAL, "banking77"):
        row.update(
            n_options=2,
            option_order=[1, 0] if permuted else [0, 1],
            perturbation=variant,
        )
    if subset in IMAGE_SLICES:
        row["image_path"] = f"images/{subset}.png"
    return row


def test_leanmcp_loads_fourteen_case_files_and_skips_withheld_before_selection(
    tmp_path,
):
    for subset in LEAN_SLICES:
        row = lean_case(subset)
        rows = [row]
        if subset in (*POSITIONAL, "banking77") and subset != "medmcqa":
            rows.append(lean_case(subset, "permuted"))
        if subset in IMAGE_SLICES:
            asset(tmp_path / row["image_path"], PNG if subset == "vqa_rad" else RENDER)
        if subset == "sst5":
            rows.extend(
                [
                    {
                        "case_id": "private-text",
                        "state_withheld": "publisher license",
                        "state_hash": "abc",
                    },
                    {
                        "case_id": "private-flag",
                        "state_withheld": True,
                        "state_hash": "def",
                    },
                ]
            )
        jsonl(tmp_path / f"cases/{subset}.jsonl", *rows)
    samples, meta = load(tmp_path, "leanmcp-jevbench")
    assert meta["source_files"] == [
        f"cases/{name}.jsonl" for name in sorted(LEAN_SLICES)
    ]
    assert meta["split"] is None
    assert meta["available_samples"] == meta["available_questions"] == 18
    assert meta["rows_read"] == 20
    assert meta["skipped_withheld"] == 2
    assert meta["withheld"] == [
        {"case_id": "private-text", "state_hash": "abc", "reason": "publisher license"},
        {"case_id": "private-flag", "state_hash": "def", "reason": True},
    ]
    cases = {s.sample_id: s for s in samples}
    for subset in IMAGE_SLICES:
        sample = cases[f"{subset}-none"]
        assert sample.media[0].source() == tmp_path / "images" / f"{subset}.png"
        assert sample.slice_tags["modality"] == "image"
    for subset in POSITIONAL:
        original = cases[f"{subset}-none"]
        assert original.option_ids == {"local": {"a": "0", "b": "1"}}
        assert original.option_order == [0, 1]
        assert original.family_id == f"{subset}-1"
        assert original.perturbation == "none"
        assert original.metadata["license"] == "fixture terms"
        assert original.state == {"nested": ["published clipped text…"]}
        if subset != "medmcqa":
            twin = cases[f"{subset}-permuted"]
            assert twin.option_order == [1, 0]
            assert twin.option_ids == {"local": {"a": "1", "b": "0"}}
            assert twin.targets["local"]["hard_label"] == "b"
    # Preserve the unpaired original for accuracy. The robustness metric counts its missing twin.
    assert [s.sample_id for s in samples if s.family_id == "medmcqa-1"] == [
        "medmcqa-none"
    ]
    base, twin = cases["banking77-none"], cases["banking77-permuted"]
    assert (
        base.option_ids
        == twin.option_ids
        == {"local": {"card_delivery": "card_delivery", "cash_fee": "cash_fee"}}
    )
    assert list(twin.questions["local"]["criteria"]) == ["cash_fee", "card_delivery"]
    assert cases["sst5-none"].targets["local"]["hard_label"] == "2"
    assert cases["aegis2-none"].targets["local"]["hard_label"] == "false"


def test_workflow_selection_cannot_mix_all_with_component_before_download():
    with pytest.raises(DatasetError, match="all cannot be combined"):
        load_dataset_samples("typed-decisions", subsets=["all", "invoice_processing"])


def test_leanmcp_missing_state_and_authored_split_guard(tmp_path):
    jsonl(
        tmp_path / "cases/sst5.jsonl",
        {**lean_case("sst5"), "state_withheld": " ", "state": None},
    )
    with pytest.raises(DatasetError, match="missing state"):
        load(tmp_path, "leanmcp-jevbench", "sst5")
    with pytest.raises(DatasetError, match="no split"):
        load_dataset_samples("leanmcp-jevbench", split="test")


IMAGE = "visualdecisionbench_image"
VIDEO = "visualdecisionbench_video"


def visual_record(sid, *, video=False, two_questions=False):
    kind, path = (
        ("video", "assets/clip.mp4") if video else ("image", "assets/photo.png")
    )
    qs = {"q0": NOUL if video else SCORE}
    distributions = {
        "q0": {"false": 1, "true": 0} if video else {"0": 1, "1": 0, "2": 0}
    }
    if two_questions:
        qs["q1"] = CHOICE
        distributions["q1"] = {"a": 0, "b": 1}
    return native_record(
        messages(text("Before"), url(kind, path), text("After")),
        qs,
        distributions,
        [path],
        benchmark_record_id=sid,
        source="motion" if video else "ava_aesthetics",
        benchmark_subset=VIDEO if video else IMAGE,
    )


def flatten(row):
    request, meta = row["request"], row["meta"]
    return [
        {
            "state_id": meta["benchmark_record_id"],
            "group_id": row["group_id"],
            "subset": meta["benchmark_subset"],
            "modality": "video" if meta["benchmark_subset"] == VIDEO else "image",
            "state_json": json.dumps(request["state"]),
            "question_id": qid,
            "question_type": q["type"],
            "question_json": json.dumps(q),
            "target_json": json.dumps(row["targets"][qid]),
            "media_paths": [e["path"] for e in row["assets"]],
            "source": meta["source"],
        }
        for qid, q in request["questions"].items()
    ]


def test_visual_views_archive_ava_exclusion_and_video_frames(tmp_path):
    photo, clip = visual_record("photo-1"), visual_record("clip-1", video=True)
    combined = jsonl(tmp_path / "eval.jsonl", clip, photo)
    component = jsonl(tmp_path / (IMAGE + ".jsonl"), photo)
    with zipfile.ZipFile(tmp_path / "assets.zip", "w") as archive:
        archive.writestr("assets/photo.png", PNG)
        archive.writestr("assets/clip.mp4", MP4)
    [picture], meta = load(tmp_path, "visual-decision-bench")
    assert meta["source_files"] == [component.name]
    [video], meta = load(tmp_path, "visual-decision-bench", VIDEO)
    assert meta["source_files"] == [combined.name]
    all_samples, meta = load(tmp_path, "visual-decision-bench", "all")
    assert meta["source_files"] == [combined.name]
    assert [s.sample_id for s in all_samples] == ["clip-1", "photo-1"]
    assert picture.question_tags["q0"] == {"source": "ava_aesthetics"}
    assert picture.targets["q0"] == {
        "target_origin": "human_soft",
        "hard_label": None,
        "accepted_labels": [],
        "exclude_from_hard_accuracy": True,
        "probabilities": {"0": 1, "1": 0, "2": 0},
    }
    picture_state = serialize_systemone_request(picture)["state"]
    assert picture_state == messages(
        text("Before"), url("image", data_url(PNG)), text("After")
    )
    assert video.targets["q0"]["hard_label"] == "false"
    assert video.media[0].num_frames == 16
    projected = serialize_systemone_request(video, WireOptions(video_capable=True))
    assert projected["state"] == messages(
        text("Before"),
        {
            "type": "video_url",
            "video_url": {"url": data_url(MP4, "video/mp4"), "num_frames": 16},
        },
        text("After"),
    )
    component.write_text("malformed chosen view\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"visualdecisionbench_image.jsonl:1"):
        load(tmp_path, "visual-decision-bench")


def test_visual_parquet_regroups_interleaved_rows_before_cli_limit(
    tmp_path, monkeypatch
):
    from vllm_jev.eval import cli
    from vllm_jev.eval.transport import HttpSystemOneTransport, TransportResponse

    a, b = visual_record("A", two_questions=True), visual_record("B")
    component = jsonl(tmp_path / f"{IMAGE}.jsonl", a, b)
    asset(tmp_path / "assets/photo.png", PNG)
    grouped, _ = load(tmp_path, "visual-decision-bench")
    a0, a1 = flatten(a)
    [b0] = flatten(b)
    shard = f"data/{IMAGE}.parquet"
    parquet(tmp_path / shard, [a0, b0, a1])
    component.unlink()
    flattened, meta = load(tmp_path, "visual-decision-bench")
    assert meta["source_files"] == [shard]
    assert [(s.sample_id, list(s.questions)) for s in flattened] == [
        ("A", ["q0", "q1"]),
        ("B", ["q0"]),
    ]
    for original, flat in zip(grouped, flattened):
        assert (
            original.group_id,
            original.state,
            original.questions,
            original.targets,
            original.question_tags,
        ) == (
            flat.group_id,
            flat.state,
            flat.questions,
            flat.targets,
            flat.question_tags,
        )
        assert serialize_systemone_request(original) == serialize_systemone_request(
            flat
        )

    calls = []

    def post(transport, payload):
        calls.append(payload)
        return TransportResponse(
            http_status=200,
            body={
                "answers": {
                    "q0": {"type": "score", "probabilities": {"0": 1, "1": 0, "2": 0}},
                    "q1": {"type": "choice", "probabilities": {"a": 0, "b": 1}},
                }
            },
        )

    monkeypatch.setattr(HttpSystemOneTransport, "health", lambda self: {})
    monkeypatch.setattr(HttpSystemOneTransport, "post_systemone", post)
    report_path = tmp_path / "report.json"
    assert (
        cli.main(
            [
                "--url",
                "http://127.0.0.1",
                "--dataset",
                "visual-decision-bench",
                "--dataset-dir",
                str(tmp_path),
                "--limit",
                "1",
                "--report-json",
                str(report_path),
            ]
        )
        == 0
    )
    assert calls == [serialize_systemone_request(grouped[0])]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dataset"]["samples_after_selection"] == 1
    assert report["dataset"]["questions_before_selection"] == 3
    assert report["dataset"]["questions_after_selection"] == 2
    assert (
        report["accuracy"]["eligible"]
        == report["calibration"]["human_soft"]["valid"]
        == 1
    )


def test_visual_all_uses_components_once_and_preserves_flat_per_question_source(
    tmp_path,
):
    clip = visual_record("clip", video=True)
    image = visual_record("photo")
    [soft] = flatten(image)
    hard = {**soft, "source": "another_source", "question_id": "q1"}
    parquet(tmp_path / f"data/{IMAGE}.parquet", [soft, hard])
    jsonl(tmp_path / f"{VIDEO}.jsonl", clip)
    # The subset JSONL outranks its own flat shard when eval.jsonl is absent.
    asset(tmp_path / f"data/{VIDEO}.parquet", b"unselected view")
    [picture, movie], info = load(tmp_path, "visual-decision-bench", "all")
    assert info["source_files"] == [f"data/{IMAGE}.parquet", f"{VIDEO}.jsonl"]
    assert [picture.sample_id, movie.sample_id] == ["photo", "clip"]
    assert picture.targets["q0"]["target_origin"] == "human_soft"
    assert picture.targets["q0"]["exclude_from_hard_accuracy"]
    assert picture.targets["q1"]["target_origin"] == "hard"
    assert picture.targets["q1"]["hard_label"] == "0"
    assert picture.question_tags == {
        "q0": {"source": "ava_aesthetics"},
        "q1": {"source": "another_source"},
    }


@pytest.mark.parametrize(
    "bad_field", ["question_id", "group_id", "state_json", "media_paths"]
)
def test_visual_parquet_rejects_duplicate_qid_or_inconsistent_shared_state(
    tmp_path, bad_field
):
    first, second = flatten(visual_record("A", two_questions=True))
    second[bad_field] = {
        "question_id": "q0",
        "group_id": "different",
        "state_json": '"changed"',
        "media_paths": ["another.png"],
    }[bad_field]
    parquet(tmp_path / f"data/{IMAGE}.parquet", [first, second])
    with pytest.raises(
        DatasetError, match=r"parquet:2: (duplicate question|inconsistent shared state)"
    ):
        load(tmp_path, "visual-decision-bench")


@pytest.mark.parametrize(
    ("config", "filename", "archive_name", "split"),
    [
        (
            "test_actions",
            "eval_sokoban/single_step.jsonl",
            "single_step_assets.zip",
            "test",
        ),
        ("training_actions", "train_sokoban/train.jsonl", "assets.zip", "train"),
    ],
)
def test_game_state_identity_parent_relative_assets_and_solver_ties(
    tmp_path, config, filename, archive_name, split
):
    path = "boards/state.png"
    q = {
        "type": "choice",
        "instructions": "往哪个方向走？",
        "criteria": {"up": "上", "right": "右", "down": "下", "left": "左"},
    }
    optimal = {"up": 0.5, "right": 0, "down": 0, "left": 0.5}
    original = native_record(
        messages(url("image", path)),
        {"next_action": q},
        {"next_action": optimal},
        [path],
        record_id="published",
        solver_reference_move="left",
    )
    fallback_id = {**original, "meta": {}}
    fallback_id["targets"] = {
        "next_action": {"probabilities": {"up": 0, "right": 1, "down": 0, "left": 0}}
    }
    data_file = jsonl(tmp_path / filename, original, fallback_id)
    data_file.write_text("\n" + data_file.read_text(encoding="utf-8"), encoding="utf-8")
    # A decoy beside the dataset root catches resolution against the wrong parent.
    asset(tmp_path / path, RENDER)
    with zipfile.ZipFile(data_file.parent / archive_name, "w") as archive:
        archive.writestr(path, PNG)
    selected = () if config == "test_actions" else (config,)
    [sample, second], meta = load(tmp_path, "valen-eval-game", *selected)
    assert (meta["split"], meta["subsets"]) == (split, [config])
    assert [sample.sample_id, second.sample_id] == ["published", filename + ":3"]
    assert sample.group_id == second.group_id == "shared-group"
    assert sample.targets["next_action"]["target_origin"] == "solver_tie"
    assert sample.targets["next_action"]["accepted_labels"] == ["up", "left"]
    assert sample.targets["next_action"]["probabilities"] == optimal
    assert second.targets["next_action"]["target_origin"] == "solver_tie"
    assert second.targets["next_action"]["accepted_labels"] == ["right"]
    assert serialize_systemone_request(sample) == {
        "state": messages(url("image", data_url(PNG))),
        "questions": {"next_action": q},
    }
    assert list(sample.questions["next_action"]["criteria"]) == [
        "up",
        "right",
        "down",
        "left",
    ]


@pytest.mark.parametrize(
    ("config", "split", "reason"),
    [
        ("full_games", None, "interactive game"),
        ("test_actions", "train", "invalid split"),
        ("training_actions", "test", "invalid split"),
    ],
)
def test_game_rejects_incompatible_selections_before_hub_lookup(config, split, reason):
    with pytest.raises(DatasetError, match=reason):
        load_dataset_samples("valen-eval-game", subsets=[config], split=split)


def ocr_row(item_id=95, label="pos"):
    return {
        "item_id": item_id,
        "label": label,
        "category": "table",
        "lang": "zh",
        "source": "fixture",
        "scenario": "scan",
        "model": "ocr",
        "page_id": "p-7",
        "image_path": "images/00095.png",
        "render_image_path": "renders/00096.png",
        "ocr_text": "单元格",
        "error_type": None if label == "pos" else "omission",
        "error_types_secondary": None,
        "error_evidence": None if label == "pos" else "omitted second row",
    }


def test_ocr_raw_image_roles_polarity_and_nullable_slices(tmp_path):
    good, bad = ocr_row(), ocr_row(96, "neg")
    jsonl(tmp_path / "data/jevocrbench.jsonl", good, bad)
    asset(tmp_path / good["image_path"], PNG)
    asset(tmp_path / good["render_image_path"], RENDER)
    asset(tmp_path / "viewer/test-00000-of-00001.parquet", b"unselected")
    samples, meta = load(tmp_path, "jev-ocr-bench")
    assert meta["source_files"] == ["data/jevocrbench.jsonl"]
    assert meta["subsets"] == ["raw"]
    for sample, row, label in zip(samples, [good, bad], ["true", "false"]):
        assert sample.sample_id == str(row["item_id"])
        assert sample.targets["decision"]["hard_label"] == label
        assert sample.targets["decision"]["target_origin"] == "hard"
        assert sample.slice_tags == {
            "category": "table",
            "lang": "zh",
            "source": "fixture",
            "model": "ocr",
            "error_type": row["error_type"],
            "modality": "image",
            "subset": "raw",
        }
        assert sample.metadata["error_evidence"] == row["error_evidence"]
        [source, render] = sample.media
        assert (source.reference, render.reference) == (
            "images/00095.png",
            "renders/00096.png",
        )
        assert sample.questions["decision"]["type"] == "noul"
        assert sample.questions["decision"]["instructions"].strip()
        assert "criteria" not in sample.questions["decision"]
        assert serialize_systemone_request(sample)["state"] == messages(
            url("image", data_url(PNG)), text("单元格"), url("image", data_url(RENDER))
        )
    jsonl(tmp_path / "data/jevocrbench.jsonl", {**good, "label": "yes"})
    with pytest.raises(DatasetError, match="unknown OCR polarity"):
        load(tmp_path, "jev-ocr-bench", "raw")


def test_ocr_parquet_reads_each_roles_embedded_bytes_or_own_raw_path(tmp_path):
    row = ocr_row()
    # In each row the on-disk copy of the embedded role holds different bytes.
    # Both roles also have a missing feature on another row.
    embedded = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOQXHkbAAJ8AZ6glNhPAAAAAElFTkSuQmCC"
    )
    both_roles = [
        {
            **row,
            "source_image": {"bytes": embedded, "path": None},
            "render_image": None,
        },
        {
            **row,
            "item_id": 96,
            "source_image": None,
            "render_image": {"bytes": embedded, "path": None},
        },
    ]
    parquet(tmp_path / "viewer/test-00000-of-00001.parquet", both_roles)
    asset(tmp_path / row["image_path"], RENDER)
    asset(tmp_path / row["render_image_path"], PNG)
    samples, meta = load(tmp_path, "jev-ocr-bench")
    assert meta["subsets"] == ["default"]
    assert meta["source_files"] == ["viewer/test-00000-of-00001.parquet"]
    for sample, (source, render) in zip(samples, [(embedded, PNG), (RENDER, embedded)]):
        assert serialize_systemone_request(sample)["state"] == messages(
            url("image", data_url(source)),
            text("单元格"),
            url("image", data_url(render)),
        )


def test_ocr_parquet_reuses_one_image_group_across_shards(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    for shard in range(3):
        row = {
            **ocr_row(shard),
            "source_image": {"bytes": bytes([shard, 0])},
            "render_image": {"bytes": bytes([shard, 1])},
        }
        parquet(tmp_path / f"viewer/test-{shard:05}-of-00003.parquet", [row])

    decoded = []
    read_group = pq.ParquetFile.read_row_group

    def tracked_read(file, *args, **kwargs):
        table = read_group(file, *args, **kwargs)
        decoded.append(weakref.ref(table))
        return table

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", tracked_read)
    samples, _ = load(tmp_path, "jev-ocr-bench")
    assert not decoded
    for shard, sample in enumerate(samples):
        assert [m.source() for m in sample.media] == [
            bytes([shard, 0]),
            bytes([shard, 1]),
        ]
        assert len(decoded) == shard + 1
        assert sum(table() is not None for table in decoded) == 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        work = [pool.submit(sample.media[1].source) for sample in samples * 4]
        assert [f.result() for f in work] == [bytes([i, 1]) for i in range(3)] * 4
    assert sum(table() is not None for table in decoded) == 1


def canonical(sid="canonical"):
    return {
        "id": sid,
        "group_id": "same",
        "state": "fixture state",
        "questions": {"q0": NOUL},
        "gold": {"q0": False},
    }


def test_canonical_jsonl_preserves_distinct_states_and_detached_media_order(tmp_path):
    first = {
        **canonical(),
        "media": [{"type": "image", "path": p} for p in ["two.png", "one.png"]],
    }
    second = canonical("other")
    second["targets"] = second.pop("gold")
    path = jsonl(tmp_path / "user.jsonl", first, second)
    asset(tmp_path / "one.png", PNG)
    asset(tmp_path / "two.png", RENDER)
    samples, meta = load(path, "jsonl")
    assert meta["available_samples"] == meta["available_questions"] == 2
    assert [(s.sample_id, s.group_id, list(s.questions)) for s in samples] == [
        ("canonical", "same", ["q0"]),
        ("other", "same", ["q0"]),
    ]
    state = serialize_systemone_request(samples[0])["state"]
    assert state == messages(
        text("fixture state"),
        url("image", data_url(RENDER)),
        url("image", data_url(PNG)),
    )


def general_record(sid):
    path = "images/shared.png"
    return native_record(
        messages(
            text("Before"), url("image", path), text("Between"), url("image", path)
        ),
        {"q0": CHOICE},
        {"q0": {"a": 0, "b": 1}},
        [path],
        record_id=sid,
        source="image-source",
        source_split="validation",
        split="eval",
    )


def test_general5k_root_view_wins_over_per_source_copies_and_keeps_explicit_ids(
    tmp_path,
):
    rows = [general_record("explicit-id-1"), general_record("explicit-id-2")]
    path = jsonl(tmp_path / "train.jsonl", *rows)
    path.write_text("\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    jsonl(tmp_path / "image-source.jsonl", *rows)
    jsonl(tmp_path / "sources/image-source.jsonl", *rows)
    with zipfile.ZipFile(tmp_path / "assets.zip", "w") as archive:
        archive.writestr("images/shared.png", PNG)
    samples, meta = load(tmp_path, "jsonl")
    assert meta["split"] == "test"
    assert meta["source_files"] == ["train.jsonl"]
    assert meta["available_samples"] == meta["rows_read"] == 2
    assert [s.sample_id for s in samples] == ["explicit-id-1", "explicit-id-2"]
    for sample in samples:
        assert sample.group_id == "shared-group"
        assert sample.metadata == {"split": "eval", "source_split": "validation"}
        assert sample.targets["q0"]["hard_label"] == "b"
        assert serialize_systemone_request(sample) == {
            "state": messages(
                text("Before"),
                url("image", data_url(PNG)),
                text("Between"),
                url("image", data_url(PNG)),
            ),
            "questions": {"q0": CHOICE},
        }


@pytest.mark.parametrize("declared", ["train", None])
def test_native_jsonl_checks_requested_split_beyond_selected_limit(tmp_path, declared):
    first, second = general_record("first"), general_record("second")
    if declared is None:
        del second["meta"]["split"]
    else:
        second["meta"]["split"] = declared
    path = jsonl(tmp_path / "items.jsonl", first, second)
    with pytest.raises(
        DatasetError, match=r"items.jsonl:2: meta.split .*requested split 'test'"
    ):
        load(path, "jsonl", split="test", limit=1)
    _, manifest = load(path, "jsonl")
    assert manifest["split"] is None


def test_native_jsonl_treats_eval_as_test_independent_of_source_split(tmp_path):
    first, second = general_record("first"), general_record("second")
    first["meta"]["source_split"] = "train"
    second["meta"]["split"] = "test"
    path = jsonl(tmp_path / "items.jsonl", first, second)
    samples, manifest = load(path, "jsonl", split="test")
    assert [s.metadata["split"] for s in samples] == ["eval", "test"]
    assert manifest["split"] == "test"


def test_generic_jsonl_ambiguous_location_mixed_envelope_and_missing_id(tmp_path):
    jsonl(tmp_path / "a.jsonl", canonical("a"))
    path = jsonl(tmp_path / "train.jsonl", canonical("b"))
    with pytest.raises(ValueError, match="name the input file"):
        load(tmp_path, "jsonl")
    for row, reason in [
        ({**general_record("id"), "state": "canonical"}, "mixed native"),
        (general_record("  "), "record_id"),
        ({**canonical(), "targets": {"q0": False}}, "exactly one"),
        ({**canonical(), "id": ""}, "id must be a nonblank"),
        ({**canonical(), "assets": [], "media": []}, "either assets or media"),
    ]:
        jsonl(path, row)
        with pytest.raises(DatasetError, match=reason):
            load(path, "jsonl")


@pytest.mark.parametrize(
    ("gold", "reason"),
    [
        (
            {
                "q0": {
                    "probabilities": {"false": 0.25, "true": 0.25},
                    "target_origin": "human_soft",
                }
            },
            "mass",
        ),
        (
            {
                "q0": {
                    "probabilities": {"false": 0.5, "true": float("nan")},
                    "target_origin": "teacher_soft",
                }
            },
            "non-finite",
        ),
        ({"q0": {"probabilities": {"true": 1}}}, "probability keys"),
        ({"q1": False}, "question and target IDs"),
        ({"q0": {"probabilities": {"false": 0.7, "true": 0.3}}}, "hard target"),
        ({"q0": {"hard_label": True, "accepted_labels": ["false"]}}, "accepted_labels"),
        (
            {"q0": {"hard_label": True, "target_origin": "teacher_soft"}},
            "requires a distribution",
        ),
    ],
)
def test_malformed_targets_are_dataset_errors_with_source_location(
    tmp_path, gold, reason
):
    jsonl(tmp_path / "items.jsonl", {**canonical(), "gold": gold})
    with pytest.raises(DatasetError, match=rf"items.jsonl:1: .*{reason}"):
        load(tmp_path, "jsonl")


def test_duplicate_identities_and_nested_json_keys_cannot_overwrite_gold(tmp_path):
    path = jsonl(tmp_path / "items.jsonl", canonical(), canonical())
    with pytest.raises(DatasetError, match=r"items.jsonl:2: duplicate sample ID"):
        load(tmp_path, "jsonl")
    path.write_text(
        '{"id":"valid","state":"s","questions":{"q0":{"type":"noul","instructions":"ok?"}},"gold":{"q0":true,"q0":false}}\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"items.jsonl:1: duplicate JSON key: 'q0'"):
        load(tmp_path, "jsonl")


def test_unshuffled_limit_bounds_inline_payloads_and_counts_all_rows(
    tmp_path, monkeypatch
):
    from vllm_jev.eval import cli
    from vllm_jev.eval.transport import HttpSystemOneTransport, TransportResponse

    path = tmp_path / "inline.jsonl"
    image = data_url(PNG + bytes(96 * 1024))
    state = messages(url("image", image))
    with path.open("w", encoding="utf-8") as stream:
        for number in range(64):
            row = {**canonical(str(number)), "state": state}
            if number % 2:
                row["questions"]["q1"] = NOUL
                row["gold"]["q1"] = True
            stream.write(json.dumps(row) + "\n")

    monkeypatch.setattr(HttpSystemOneTransport, "health", lambda self: {})
    monkeypatch.setattr(
        HttpSystemOneTransport,
        "post_systemone",
        lambda self, payload: TransportResponse(
            http_status=200, body={"answers": {"q0": {"type": "noul", "noul": 0}}}
        ),
    )
    report_path = tmp_path / "report.json"
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        result = cli.main(
            [
                "--url",
                "http://127.0.0.1",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(path),
                "--limit",
                "1",
                "--report-json",
                str(report_path),
            ]
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert result == 0
    info = json.loads(report_path.read_text(encoding="utf-8"))["dataset"]
    assert (
        info["samples_before_selection"],
        info["questions_before_selection"],
        info["samples_after_selection"],
        info["questions_after_selection"],
    ) == (64, 96, 1, 1)
    # Allow several in-flight copies of a line during parsing, well below all 64.
    assert peak - baseline < 24 * len(image)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(canonical("63")) + "\n")
    with pytest.raises(DatasetError, match=r"inline.jsonl:65: duplicate sample ID"):
        load(path, "jsonl", limit=1)


@pytest.mark.parametrize(
    "name",
    [
        "../other/image.png",
        "/absolute.png",
        r"C:\outside.png",
        r"\\server\share\image.png",
        "https://example.invalid/photo.png",
    ],
)
def test_relative_media_paths_are_validated_before_access(tmp_path, name):
    jsonl(
        tmp_path / "local.jsonl",
        {**canonical(), "media": [{"type": "image", "path": name}]},
    )
    with pytest.raises(DatasetError, match=r"local.jsonl:1: unsafe relative path"):
        load(tmp_path, "jsonl")


def test_symlink_escape_is_a_dataset_error(tmp_path):
    dataset = tmp_path / "dataset"
    path = jsonl(
        dataset / "local.jsonl",
        {**canonical(), "media": [{"type": "image", "path": "link.png"}]},
    )
    asset(tmp_path / "outside.png", PNG)
    try:
        (dataset / "link.png").symlink_to(tmp_path / "outside.png")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("this Windows account lacks symlink creation privileges")
        raise
    with pytest.raises(DatasetError, match="escapes dataset root"):
        load(path, "jsonl")


def test_missing_local_inputs_do_not_fall_back_to_hub(tmp_path):
    path = jsonl(
        tmp_path / "local.jsonl",
        {**canonical(), "media": [{"type": "image", "path": "missing.png"}]},
    )
    [sample], _ = load(path, "jsonl")
    with pytest.raises(SampleFailure) as error:
        serialize_systemone_request(sample)
    assert error.value.kind == "missing_media"
    with pytest.raises(FileNotFoundError, match="missing dataset file"):
        load(tmp_path, "jev-bench", "boolq")


def test_distinct_unicode_zip_members_have_distinct_cache_paths(tmp_path):
    names = ["caf\u00e9.png", "cafe\u0301.png"]
    row = native_record(
        messages(*(url("image", name) for name in names)),
        {"q": NOUL},
        {"q": {"false": 1, "true": 0}},
        names,
        record_id="both-images",
    )
    source = jsonl(tmp_path / "items.jsonl", row)
    with zipfile.ZipFile(tmp_path / "assets.zip", "w") as archive:
        archive.writestr(names[0], PNG)
        archive.writestr(names[1], RENDER)
    [sample], _ = load(source, "jsonl")
    paths = [asset.source() for asset in sample.media]
    assert len({unicodedata.normalize("NFC", str(path)) for path in paths}) == 2
    assert [path.read_bytes() for path in paths] == [PNG, RENDER]


@pytest.mark.parametrize(
    "damage", ["invalid_deflate", "invalid_lzma", "bad_crc", "eof", "io"]
)
def test_unreadable_zip_member_fails_only_its_sample(tmp_path, monkeypatch, damage):
    from vllm_jev.eval import cli
    from vllm_jev.eval.transport import HttpSystemOneTransport, TransportResponse

    def row(sid):
        name = sid + ".png"
        return native_record(
            messages(url("image", name)),
            {"q": NOUL},
            {"q": {"false": 1, "true": 0}},
            [name],
            record_id=sid,
        )

    source = jsonl(tmp_path / "items.jsonl", row("bad"), row("good"))
    archive_path = tmp_path / "assets.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        compression = {
            "bad_crc": zipfile.ZIP_STORED,
            "invalid_lzma": zipfile.ZIP_LZMA,
        }.get(damage, zipfile.ZIP_DEFLATED)
        archive.writestr("bad.png", PNG, compress_type=compression)
        info = archive.getinfo("bad.png")
        archive.writestr("good.png", RENDER, compress_type=zipfile.ZIP_DEFLATED)
    if damage in ("invalid_deflate", "invalid_lzma", "bad_crc"):
        with archive_path.open("r+b") as stream:
            stream.seek(info.header_offset + len(info.FileHeader()))
            if damage == "invalid_lzma":
                # The LZMA properties follow the two-byte version and two-byte size.
                stream.seek(4, 1)
                stream.write(b"\xff")
            else:
                # Invalid DEFLATE block type or wrong CRC for the stored member.
                stream.write(b"\x07")
    else:
        read = zipfile.ZipExtFile.read

        def fail_bad_member(member, *args):
            if member.name == "bad.png":
                raise (EOFError if damage == "eof" else OSError)("member read failed")
            return read(member, *args)

        monkeypatch.setattr(zipfile.ZipExtFile, "read", fail_bad_member)

    calls = []

    def post(transport, payload):
        calls.append(payload["state"])
        return TransportResponse(
            http_status=200,
            body={"answers": {"q": {"type": "noul", "noul": 0}}},
        )

    monkeypatch.setattr(HttpSystemOneTransport, "health", lambda self: {})
    monkeypatch.setattr(HttpSystemOneTransport, "post_systemone", post)
    report_path = tmp_path / "report.json"
    assert (
        cli.main(
            [
                "--url",
                "http://127.0.0.1",
                "--dataset",
                "jsonl",
                "--dataset-dir",
                str(source),
                "--report-json",
                str(report_path),
            ]
        )
        == 0
    )
    assert calls == [messages(url("image", data_url(RENDER)))]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["failures"]["by_reason"] == {"media_error": 1}
    assert report["failures"]["examples"][0]["sample_id"] == "bad"
    assert report["accuracy"]["eligible"] == 2
    assert report["accuracy"]["correct"] == 1


@pytest.mark.parametrize("kind", ["parent", "absolute", "drive", "symlink"])
def test_zip_validates_even_unreferenced_members_before_returning_a_safe_asset(
    tmp_path, kind, monkeypatch
):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(cache))
    row = visual_record("safe-id")
    jsonl(tmp_path / f"{IMAGE}.jsonl", row)
    link = zipfile.ZipInfo("assets/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    bad_member = {
        "parent": "../escape.png",
        "absolute": str(tmp_path / "escape.png"),
        "drive": "D:/escape.png",
        "symlink": link,
    }[kind]
    with zipfile.ZipFile(tmp_path / "assets.zip", "w") as archive:
        archive.writestr("assets/photo.png", PNG)
        archive.writestr(bad_member, b"inert fixture")
    [sample], _ = load(tmp_path, "visual-decision-bench")
    with pytest.raises(DatasetError, match="unsafe"):
        serialize_systemone_request(sample)
    assert not any(path.is_file() for path in cache.rglob("*"))
    assert not (tmp_path / "assets/photo.png").exists()
    assert not (tmp_path / "escape.png").exists()


def test_hub_only_fetches_selected_data_and_media_at_resolved_revision(
    tmp_path, monkeypatch
):
    selected = "cases/scienceqa_image.jsonl"
    row = lean_case("scienceqa_image")
    photo = row["image_path"]
    jsonl(
        tmp_path / selected,
        row,
        {**row, "case_id": "unused", "image_path": "images/unused.png"},
    )
    asset(tmp_path / photo, PNG)
    repo, commit = "Leanmcp/jevbench", "1234567890" * 4
    resolutions, downloads = [], []

    class Api:
        def dataset_info(self, repo_id, revision):
            resolutions.append((repo_id, revision))
            return SimpleNamespace(
                sha=commit,
                siblings=[
                    SimpleNamespace(rfilename=name)
                    for name in [
                        selected,
                        photo,
                        "images/unused.png",
                        "cases/vqa_rad.jsonl",
                        "unselected.zip",
                    ]
                ],
            )

    def download(**kwargs):
        downloads.append(kwargs)
        return tmp_path / kwargs["filename"]

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Api, hf_hub_download=download),
    )
    samples, meta = load_dataset_samples(
        "leanmcp-jevbench", subsets=["scienceqa_image"], revision="reviewed-tag"
    )
    assert resolutions == [(repo, "reviewed-tag")]
    assert (meta["revision"], meta["source"]) == (commit, repo)
    common = {"repo_type": "dataset", "repo_id": repo, "revision": commit}
    assert downloads == [{**common, "filename": selected}]
    assert serialize_systemone_request(samples[0])["state"]["messages"][0]["content"][
        -1
    ] == url("image", data_url(PNG))
    assert downloads == [
        {**common, "filename": selected},
        {**common, "filename": photo},
    ]
