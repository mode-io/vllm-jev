"""Published JevBench record codec, including the three human-soft encodings."""

from __future__ import annotations

from ..schema import EvalSample, strict_json_loads
from .base import (
    DatasetAdapter,
    fields,
    location,
    nonblank,
    object_field,
    question_maps,
    require,
    select_split,
    select_subsets,
)

CONFIGS = (
    "banking77",
    "clinc150",
    "massive",
    "ledgar",
    "go_emotions",
    "mmlu",
    "arc_challenge",
    "mnli",
    "chaosnli",
    "boolq",
    "fever_evidence",
    "paws",
    "civil_comments",
    "sms_spam",
    "strategyqa_closed",
    "strategyqa_grounded",
    "sst5",
    "yelp5",
    "helpsteer2_helpfulness",
    "helpsteer2_verbosity",
    "stsb",
    "measuring_hate_speech",
)


def _target(config, primitive, label, soft):
    nonblank(label, "published label")
    if primitive == "noul":
        require(label in ("0", "1"), "expected literal noul label 0 or 1")
        label = label == "1"
    if soft is None:
        return label
    probabilities = strict_json_loads(soft)
    if config == "civil_comments":
        require(
            type(probabilities) in (float, int), "expected a scalar human probability"
        )
        probabilities = {"false": 1 - probabilities, "true": probabilities}
    elif config == "measuring_hate_speech":
        require(isinstance(probabilities, list), "expected ordered human probabilities")
        probabilities = {str(i): p for i, p in enumerate(probabilities)}
    else:
        require(
            config in ("go_emotions", "chaosnli"), f"unexpected soft label for {config}"
        )
    return {
        "hard_label": label,
        "target_origin": "human_soft",
        "probabilities": probabilities,
    }


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        subsets = select_subsets(subsets, CONFIGS, ["all"], expand_all=True)
        split = select_split(split, ("test", "train", "validation"), "test")
        require(
            "chaosnli" not in subsets or split == "test", "chaosnli only provides test"
        )
        return subsets, split

    def load(self, source, subsets, split):
        for config in subsets:
            filename = f"data/{config}/{split}.jsonl"
            for number, row in source.rows(filename):
                with location(f"{filename}:{number}"):
                    fields(
                        row,
                        "id",
                        "source",
                        "primitive",
                        "split",
                        "state",
                        "question",
                        "label",
                        "soft_label",
                        "meta",
                    )
                    require(row["split"] == split, "row split mismatch")
                    state = strict_json_loads(row["state"])
                    question = object_field(
                        strict_json_loads(row["question"]), "question"
                    )
                    meta = object_field(strict_json_loads(row["meta"]), "meta")
                    require(state is not None, "missing state")
                    require(
                        question.get("type") == row["primitive"], "primitive mismatch"
                    )
                    gold = _target(
                        config, row["primitive"], row["label"], row["soft_label"]
                    )
                    qs, targets = question_maps(
                        {"decision": question}, {"decision": gold}, fallback=True
                    )
                    yield EvalSample(
                        nonblank(row["id"], "id"),
                        state,
                        qs,
                        targets,
                        slice_tags={
                            "subset": config,
                            "source": row["source"],
                            "modality": "text",
                        },
                        metadata=meta,
                    )
