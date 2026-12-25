"""Read authored case files, preserving withholding and option-order provenance."""

from __future__ import annotations

from ..schema import EvalSample
from .base import (
    DatasetAdapter,
    fields,
    location,
    media_assets,
    nonblank,
    question_maps,
    require,
    select_subsets,
)

POSITIONAL = ("medmcqa", "mmlu_pro", "medqa_usmle", "scienceqa_text")
SLICES = (
    *POSITIONAL,
    "banking77",
    "pubmedqa",
    "scienceqa_image",
    "vqa_rad",
    "aegis2",
    "jailbreak_classification",
    "aegis2_response",
    "prompt_injections",
    "atbench500",
    "sst5",
)


def _option_ids(subset, question, row):
    if subset not in (*POSITIONAL, "banking77") or question["type"] != "choice":
        return {}
    labels = list(question["criteria"])
    order = row.get("option_order")
    if (
        type(row.get("n_options")) is not int
        or row["n_options"] != len(labels)
        or not isinstance(order, list)
        or len(order) != len(labels)
        or any(type(i) is not int for i in order)
        or set(order) != set(range(len(labels)))
    ):
        return {}
    if subset == "banking77":
        return {label: label for label in labels}
    if labels != [chr(ord("a") + i) for i in range(len(labels))]:
        return {}
    return {key: str(i) for key, i in zip(labels, order)}


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        require(split is None, "Leanmcp cases have no split")
        return select_subsets(subsets, SLICES, ["all"], expand_all=True), None

    def load(self, source, subsets, split):
        seen = set()
        for subset in subsets:
            filename = f"cases/{subset}.jsonl"
            for number, row in source.rows(filename):
                with location(f"{filename}:{number}"):
                    sid = nonblank(row["case_id"], "case_id")
                    require(sid not in seen, f"duplicate case ID {sid}")
                    seen.add(sid)
                    withheld = row.get("state_withheld")
                    if withheld is True or (
                        isinstance(withheld, str) and withheld.strip()
                    ):
                        source.metadata["skipped_withheld"] += 1
                        source.metadata["withheld"].append(
                            {
                                "case_id": sid,
                                "state_hash": row.get("state_hash"),
                                "reason": withheld,
                            }
                        )
                        continue
                    fields(
                        row, "state", "question", "question_key", "gold", "task_type"
                    )
                    require(
                        row["state"] is not None,
                        "missing state without withholding reason",
                    )
                    require(row.get("slice", subset) == subset, "case slice mismatch")
                    question, gold, kind = (
                        row["question"],
                        row["gold"],
                        row["task_type"],
                    )
                    require(question["type"] == kind, "task_type mismatch")
                    require(
                        type(gold)
                        is {"choice": str, "score": int, "noul": bool}.get(kind),
                        "unexpected case gold type",
                    )
                    qid = row["question_key"]
                    qs, targets = question_maps({qid: question}, {qid: gold})
                    image = subset in ("scienceqa_image", "vqa_rad")
                    assets = media_assets(
                        source,
                        row["state"],
                        [{"type": "image", "path": row["image_path"]}] if image else [],
                    )
                    ids = _option_ids(subset, question, row)
                    yield EvalSample(
                        sid,
                        row["state"],
                        qs,
                        targets,
                        media=assets,
                        family_id=row.get("family_id"),
                        perturbation=row.get("perturbation"),
                        option_order=row.get("option_order"),
                        n_options=row.get("n_options"),
                        option_ids={qid: ids} if ids else {},
                        slice_tags={
                            "slice": subset,
                            "subset": subset,
                            "source": row.get("source", subset),
                            "modality": "image" if image else "text",
                        },
                        metadata={
                            "license": row.get("license"),
                            "state_hash": row.get("state_hash"),
                        },
                    )
