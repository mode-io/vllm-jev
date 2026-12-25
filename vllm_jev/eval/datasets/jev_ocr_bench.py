"""Ordered source-image, candidate transcription and render verification."""

from __future__ import annotations

from bisect import bisect_right
from functools import partial
from itertools import accumulate
from threading import Lock

from ..schema import EvalSample, MediaAsset
from .base import (
    DatasetAdapter,
    fields,
    location,
    nonblank,
    object_field,
    open_parquet,
    question_maps,
    require,
    select_split,
    select_subsets,
)

RAW = "data/jevocrbench.jsonl"
FIELDS = (
    "item_id",
    "label",
    "category",
    "lang",
    "source",
    "scenario",
    "model",
    "page_id",
    "image_path",
    "render_image_path",
    "ocr_text",
    "error_type",
    "error_types_secondary",
    "error_evidence",
)
QUESTION = {
    "type": "noul",
    "instructions": (
        "Does the candidate text correctly transcribe the source image? "
        "The final image renders the candidate text."
    ),
}


class ParquetImages:
    """Share the most recently decoded image row group across the run."""

    def __init__(self):
        self.path = None
        self.lock = Lock()

    def _open_shard(self, path):
        file = open_parquet(path)
        columns = [
            name
            for name in ("source_image", "render_image")
            if name in file.schema_arrow.names
        ]
        metadata = file.metadata
        self.ends = list(
            accumulate(
                metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)
            )
        )
        self.file = file
        self.columns = columns
        self.group = None
        self.table = None
        self.path = path

    def read(self, path, number, feature, fallback):
        image = None
        with self.lock:
            if self.path != path:
                self._open_shard(path)
            if feature in self.columns:
                index = number - 1
                group = bisect_right(self.ends, index)
                offset = self.ends[group - 1] if group else 0
                if self.group != group:
                    self.table = self.file.read_row_group(group, columns=self.columns)
                    self.group = group
                image = self.table[feature][index - offset].as_py()
        if image is not None:
            with location(f"Parquet row {number}, {feature}"):
                embedded = object_field(image, feature).get("bytes")
                if embedded is not None:
                    require(isinstance(embedded, bytes), "invalid embedded image")
                    return embedded
        return fallback()


def _media(source, row, path_key, feature, read_image, number):
    path = nonblank(row[path_key], path_key)
    resolve = source.media_source(path)
    if read_image is not None:
        resolve = partial(read_image, number, feature, resolve)
    return MediaAsset("image", path, resolve)


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        selected = select_subsets(subsets, ("raw", "default"), [])
        require(len(selected) <= 1, "select one OCR representation")
        return selected, select_split(split, ("test",), "test")

    def load(self, source, subsets, split):
        raw = subsets == ["raw"] or (not subsets and source.exists(RAW))
        filenames = [RAW] if raw else source.glob("viewer/test-*-of-*.parquet")
        require(filenames, "no viewer/test-*-of-*.parquet shards found")
        config = "raw" if raw else "default"
        source.metadata["subsets"] = [config]
        image_cache = ParquetImages()
        for filename in filenames:
            read_image = (
                None if raw else partial(image_cache.read, source.file(filename))
            )
            for number, row in source.rows(filename, columns=list(FIELDS)):
                with location(f"{filename}:{number}"):
                    fields(row, *FIELDS)
                    require(type(row["item_id"]) in (int, str), "invalid item_id")
                    sid = nonblank(str(row["item_id"]), "item_id")
                    require(row["label"] in ("pos", "neg"), "unknown OCR polarity")
                    require(
                        isinstance(row["ocr_text"], str), "ocr_text must be a string"
                    )
                    qs, targets = question_maps(
                        {"decision": QUESTION}, {"decision": row["label"] == "pos"}
                    )
                    images = [
                        _media(
                            source,
                            row,
                            "image_path",
                            "source_image",
                            read_image,
                            number,
                        ),
                        _media(
                            source,
                            row,
                            "render_image_path",
                            "render_image",
                            read_image,
                            number,
                        ),
                    ]
                    parts = [
                        {
                            "type": "image_url",
                            "image_url": {"url": images[0].reference},
                        },
                        {"type": "text", "text": row["ocr_text"]},
                        {
                            "type": "image_url",
                            "image_url": {"url": images[1].reference},
                        },
                    ]
                    state = {"messages": [{"role": "user", "content": parts}]}
                    tags = {
                        key: row[key]
                        for key in ("category", "lang", "source", "model", "error_type")
                    }
                    yield EvalSample(
                        sid,
                        state,
                        qs,
                        targets,
                        media=images,
                        slice_tags={**tags, "modality": "image", "subset": config},
                        metadata={
                            key: row[key]
                            for key in (
                                "scenario",
                                "page_id",
                                "error_types_secondary",
                                "error_evidence",
                            )
                        },
                    )
