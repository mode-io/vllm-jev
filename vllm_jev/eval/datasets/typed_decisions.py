"""Five decisions share one complete structured workflow state."""

from __future__ import annotations

from ..schema import EvalSample
from .base import (
    DatasetAdapter,
    document,
    fields,
    location,
    nonblank,
    object_field,
    question_maps,
    require,
    select_split,
    select_subsets,
)

CORE = (
    "id",
    "workflow",
    "split",
    "state",
    "questions",
    "gold",
    "factors",
    "label_agreement",
    "n_questions",
)

WORKFLOWS = (
    "agent_trace_observability",
    "customer_service",
    "invoice_processing",
    "security_incidents",
)


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        return select_subsets(subsets, ("all", *WORKFLOWS), ["all"]), select_split(
            split, ("train", "test"), "test"
        )

    def load(self, source, subsets, split):
        for config in subsets:
            export = f"{config}/{split}.jsonl"
            filename = (
                export
                if source.root and source.exists(export)
                else f"{config}/{split}-00000-of-00001.parquet"
            )
            for number, row in source.rows(filename, columns=list(CORE)):
                with location(f"{filename}:{number}"):
                    fields(row, *CORE)
                    workflow = row["workflow"]
                    require(
                        row["split"] == split
                        and workflow in WORKFLOWS
                        and config in ("all", workflow),
                        "workflow or split mismatch",
                    )
                    state = document(row["state"])
                    require(state is not None, "missing state")
                    questions = object_field(document(row["questions"]), "questions")
                    gold = object_field(document(row["gold"]), "gold")
                    require(
                        type(row["n_questions"]) is int
                        and row["n_questions"] == len(questions) == 5,
                        "expected five questions per workflow state",
                    )
                    require(
                        gold.keys() == questions.keys(), "question and gold IDs differ"
                    )
                    entries = {}
                    for qid, q in questions.items():
                        with location(f"question {qid}"):
                            g = object_field(gold[qid], "gold")
                            fields(g, "type", "probabilities", "label", "confidence")
                            require(g["type"] == q["type"], "gold type mismatch")
                            require(g["label"] is not None, "missing decision label")
                            require(
                                type(g["confidence"]) in (float, int)
                                and 0 <= g["confidence"] <= 1,
                                "invalid confidence",
                            )
                            if g["type"] == "noul":
                                require(
                                    type(g.get("noul")) in (int, float)
                                    and 0 <= g["noul"] <= 1,
                                    "invalid gold noul",
                                )
                            if g["type"] == "score":
                                nonblank(g["label"], "score label")
                                require(
                                    type(g.get("score")) in (int, float)
                                    and 0 <= g["score"] <= len(q["criteria"]) - 1,
                                    "invalid gold score",
                                )
                            entries[qid] = {
                                "probabilities": g["probabilities"],
                                "target_origin": "teacher_soft",
                                "hard_label": g["label"],
                            }
                    qs, targets = question_maps(questions, entries)
                    yield EvalSample(
                        nonblank(row["id"], "id"),
                        state,
                        qs,
                        targets,
                        slice_tags={
                            "workflow": workflow,
                            "subset": config,
                            "modality": "text",
                        },
                        metadata={
                            "factors": document(row["factors"]),
                            "label_agreement": document(row["label_agreement"]),
                        },
                    )
