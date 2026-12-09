"""Static single-step Sokoban decisions with solver-supported action sets."""

from __future__ import annotations

from pathlib import PurePosixPath

from ..schema import EvalSample
from .base import (
    DatasetAdapter,
    location,
    media_assets,
    native_fields,
    nonblank,
    projected_targets,
    question_maps,
    require,
    select_split,
    select_subsets,
)

CONFIGS = {
    "test_actions": (
        "test",
        "eval_sokoban/single_step.jsonl",
        "eval_sokoban/single_step_assets.zip",
    ),
    "training_actions": (
        "train",
        "train_sokoban/train.jsonl",
        "train_sokoban/assets.zip",
    ),
}


class Adapter(DatasetAdapter):
    def selection(self, subsets, split):
        require(
            "full_games" not in (subsets or ()),
            "full_games uses eval_sokoban/levels.jsonl initial levels "
            "for an interactive game",
        )
        selected = select_subsets(subsets, CONFIGS, ["test_actions"])
        require(len(selected) == 1, "select one static Game config and its split")
        default = CONFIGS[selected[0]][0]
        return selected, select_split(split, (default,), default)

    def load(self, source, subsets, split):
        subset = subsets[0]
        _, filename, archive = CONFIGS[subset]
        parent = str(PurePosixPath(filename).parent)
        for number, row in source.rows(filename):
            with location(f"{filename}:{number}"):
                state, definitions, meta = native_fields(row)
                require(
                    set(definitions) == {"next_action"}, "expected next_action only"
                )
                question = definitions["next_action"]
                require(
                    question["type"] == "choice"
                    and set(question["criteria"]) == {"up", "down", "left", "right"},
                    "expected four direction choices",
                )
                qs, targets = question_maps(
                    definitions, projected_targets(row, {"next_action": "solver_tie"})
                )
                media = media_assets(
                    source, state, row["assets"], parent=parent, archive=archive
                )
                require(
                    len(media) == 1 and media[0].kind == "image",
                    "expected one board screenshot",
                )
                yield EvalSample(
                    nonblank(
                        meta.get("record_id", f"{filename}:{number}"), "record_id"
                    ),
                    state,
                    qs,
                    targets,
                    media=media,
                    group_id=row["group_id"],
                    slice_tags={
                        "subset": subset,
                        "source": "sokoban",
                        "modality": "image",
                    },
                )
