"""Canonical local examples and native General-5k request envelopes."""

from __future__ import annotations

from ..schema import EvalSample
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
    read_rows,
    require,
)


def _file(source):
    if source.input_file:
        require(source.input_file.lower().endswith(".jsonl"), "select a .jsonl file")
        return source.input_file
    names = source.glob("*.jsonl")
    if len(names) == 1:
        return names[0]
    if "train.jsonl" in names:
        with_iterator = read_rows(source.file("train.jsonl"))
        try:
            _, first = next(with_iterator, (0, {}))
        finally:
            with_iterator.close()
        if (
            {"request", "targets", "assets", "group_id", "meta"} <= first.keys()
            and isinstance(first["meta"], dict)
            and first["meta"].get("split") == "eval"
        ):
            return "train.jsonl"
    raise ValueError(
        "expected a single top-level .jsonl; name the input file with --dataset-dir"
    )


def _canonical(source, row):
    fields(row, "id", "state", "questions")
    sid = nonblank(row["id"], "id")
    state = row["state"]
    require(state is not None, "state is required")
    aliases = {"targets", "gold"} & row.keys()
    require(len(aliases) == 1, "supply exactly one of targets or gold")
    qs, targets = question_maps(row["questions"], row[next(iter(aliases))])
    require(not {"assets", "media"} <= row.keys(), "supply either assets or media")
    entries = row.get("media", row.get("assets", []))
    if "media" in row:
        require(
            isinstance(entries, list)
            and all(
                isinstance(e, dict) and e.get("type") in ("image", "video")
                for e in entries
            ),
            "media entries need image/video type and path",
        )
    media = media_assets(source, state, entries)
    ids = object_field(row.get("option_ids", {}), "option_ids")
    for qid, mapping in ids.items():
        require(
            qid in qs and qs[qid]["type"] == "choice",
            "option_ids require a choice question",
        )
        mapping = object_field(mapping, "semantic option map")
        require(
            mapping.keys() == qs[qid]["criteria"].keys(),
            "incomplete semantic option map",
        )
        for value in mapping.values():
            nonblank(value, "stable semantic option ID")
        require(
            len(set(mapping.values())) == len(mapping), "semantic IDs must be bijective"
        )
    tags = object_field(row.get("slice_tags", {}), "slice_tags").copy()
    tags.setdefault(
        "modality", "+".join(dict.fromkeys(m.kind for m in media)) or "text"
    )
    return EvalSample(
        sid,
        state,
        qs,
        targets,
        media=media,
        group_id=row.get("group_id"),
        family_id=row.get("family_id"),
        perturbation=row.get("perturbation"),
        option_order=row.get("option_order"),
        option_ids=ids,
        slice_tags=tags,
    )


def _native(source, row):
    state, definitions, meta = native_fields(row)
    sid = nonblank(meta["record_id"], "meta.record_id")
    qs, targets = question_maps(
        definitions, projected_targets(row, {qid: "hard" for qid in definitions})
    )
    assets = media_assets(source, state, row["assets"], archive="assets.zip")
    tags = {"modality": "+".join(dict.fromkeys(m.kind for m in assets)) or "text"}
    if "source" in meta:
        tags["source"] = meta["source"]
    return EvalSample(
        sid,
        state,
        qs,
        targets,
        media=assets,
        group_id=row["group_id"],
        slice_tags=tags,
        metadata={"split": meta.get("split"), "source_split": meta.get("source_split")},
    )


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        require(not subsets, "local jsonl selects a file, not a subset")
        require(split in (None, "test"), "native General-5k has Hub split test")
        return [], split

    def load(self, source, subsets, split):
        filename = _file(source)
        all_test = True
        for number, row in source.rows(filename):
            with location(f"{filename}:{number}"):
                if "request" in row:
                    sample = _native(source, row)
                    declared = sample.metadata["split"]
                    is_test = declared in ("test", "eval")
                    require(
                        split is None or is_test,
                        f"meta.split {declared!r} does not match requested split {split!r}",
                    )
                    all_test = all_test and is_test
                else:
                    require(split is None, "canonical JSONL has no split")
                    sample = _canonical(source, row)
                    all_test = False
                yield sample
        if all_test and source.metadata["rows_read"]:
            source.metadata["split"] = "test"
