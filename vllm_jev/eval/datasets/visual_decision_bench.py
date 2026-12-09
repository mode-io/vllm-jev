"""Alternative grouped and flattened views of VisualDecisionBench."""

from __future__ import annotations

import hashlib
import json
from tempfile import SpooledTemporaryFile

from ..schema import EvalSample, strict_json_loads
from .base import (
    DatasetAdapter,
    fields,
    location,
    media_assets,
    native_fields,
    nonblank,
    object_field,
    projected_targets,
    question_maps,
    require,
    select_split,
    select_subsets,
)

IMAGE = "visualdecisionbench_image"
VIDEO = "visualdecisionbench_video"
SUBSETS = (IMAGE, VIDEO)


def _sample(source, row, subset, sources):
    state, definitions, meta = native_fields(row)
    sid = nonblank(meta["benchmark_record_id"], "benchmark_record_id")
    modality = "video" if subset == VIDEO else "image"
    questions = object_field(definitions, "questions")
    origins = {
        qid: "human_soft"
        if subset == IMAGE and sources[qid] == "ava_aesthetics" and q["type"] == "score"
        else "hard"
        for qid, q in questions.items()
    }
    qs, targets = question_maps(questions, projected_targets(row, origins))
    media = media_assets(
        source, state, row["assets"], archive="assets.zip", video_frames=16
    )
    require(
        media and all(m.kind == modality for m in media),
        f"expected {modality} in visible state",
    )
    return EvalSample(
        sid,
        state,
        qs,
        targets,
        media=media,
        group_id=row["group_id"],
        slice_tags={"subset": subset, "modality": modality},
        question_tags={qid: {"source": value} for qid, value in sources.items()},
    )


def _grouped(source, filename, selected, *, combined):
    for number, row in source.rows(filename):
        with location(f"{filename}:{number}"):
            state, definitions, meta = native_fields(row)
            subset = meta["benchmark_subset"]
            require(subset in SUBSETS, "unknown benchmark_subset")
            if subset not in selected:
                require(combined, "incorrect subset in component file")
                continue
            yield _sample(
                source, row, subset, {qid: meta["source"] for qid in definitions}
            )


def _store(spool, data):
    offset = spool.tell()
    spool.write(data + b"\n")
    return offset


def _read(spool, offset):
    spool.seek(offset)
    return json.loads(spool.readline())


def _flat(source, filename, subset):
    # Questions for one state may be interleaved across the entire shard.
    # Keep just IDs and offsets in the index and reconstruct one state at a time.
    groups = {}
    with SpooledTemporaryFile(max_size=1024 * 1024) as spool:
        for number, row in source.rows(filename):
            with location(f"{filename}:{number}"):
                fields(
                    row,
                    "state_id",
                    "group_id",
                    "modality",
                    "state_json",
                    "question_id",
                    "question_json",
                    "target_json",
                    "media_paths",
                    "source",
                )
                sid = nonblank(row["state_id"], "state_id")
                qid = nonblank(row["question_id"], "question_id")
                require(row.get("subset", subset) == subset, "incorrect flat subset")
                modality = "video" if subset == VIDEO else "image"
                require(row["modality"] == modality, "incorrect flat modality")
                require(
                    isinstance(row["media_paths"], list), "media_paths must be an array"
                )
                state = strict_json_loads(row["state_json"])
                # Preserve object order wherever it could affect a projected prompt.
                shared = json.dumps(
                    [state, row["group_id"], row["media_paths"]]
                ).encode()
                digest = hashlib.sha256(shared).digest()
                if sid not in groups:
                    groups[sid] = (digest, _store(spool, shared), {}, number)
                expected, _, questions, _ = groups[sid]
                require(
                    digest == expected, f"inconsistent shared state or media for {sid}"
                )
                require(qid not in questions, f"duplicate question {qid} in {sid}")
                definition = strict_json_loads(row["question_json"])
                require(
                    row.get("question_type", definition["type"]) == definition["type"],
                    "question type mismatch",
                )
                target = strict_json_loads(row["target_json"])
                data = json.dumps([definition, target, row["source"]]).encode()
                questions[qid] = _store(spool, data)
        for sid, (_, offset, questions, first) in groups.items():
            source.position = f"{filename}:{first}"
            with location(source.position):
                state, group_id, paths = _read(spool, offset)
                definitions, targets, sources = {}, {}, {}
                for qid, row_offset in questions.items():
                    definitions[qid], targets[qid], sources[qid] = _read(
                        spool, row_offset
                    )
                record = {
                    "request": {"questions": definitions, "state": state},
                    "targets": targets,
                    "group_id": group_id,
                    "assets": [{"path": p} for p in paths],
                    "meta": {"benchmark_record_id": sid, "benchmark_subset": subset},
                }
                yield _sample(source, record, subset, sources)


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        return select_subsets(subsets, SUBSETS, [IMAGE], expand_all=True), select_split(
            split, ("test",), "test"
        )

    def load(self, source, subsets, split):
        combined = "eval.jsonl"
        if len(subsets) > 1 and source.exists(combined):
            yield from _grouped(source, combined, subsets, combined=True)
            return
        for subset in subsets:
            filename = f"{subset}.jsonl"
            if source.exists(filename):
                yield from _grouped(source, filename, [subset], combined=False)
            elif source.exists(combined):
                yield from _grouped(source, combined, [subset], combined=True)
            else:
                yield from _flat(source, f"data/{subset}.parquet", subset)
