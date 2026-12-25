"""Static discovery catalogue; import a loader only when its data is selected."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    source: str
    modalities: tuple[str, ...]
    question_types: tuple[str, ...]
    target_origins: tuple[str, ...]
    license_notes: str


_TYPES = ("choice", "noul", "score")
_CATALOGUE = (
    DatasetInfo(
        "jev-bench",
        "Praveenrajus/jev-bench",
        ("text",),
        _TYPES,
        ("hard", "human_soft"),
        "Mixed upstream terms; see source manifest and per-row license.",
    ),
    DatasetInfo(
        "typed-decisions",
        "LocalLLaMA/typed-decisions",
        ("text",),
        _TYPES,
        ("teacher_soft",),
        "Apache-2.0, synthetic workflows.",
    ),
    DatasetInfo(
        "leanmcp-jevbench",
        "Leanmcp/jevbench",
        ("text", "image"),
        _TYPES,
        ("hard",),
        "Per-source licenses; SST-5 state withheld.",
    ),
    DatasetInfo(
        "visual-decision-bench",
        "Valen-Team/VisualDecisionBench",
        ("image", "video"),
        _TYPES,
        ("hard", "human_soft"),
        "Mixed upstream terms, including AVA and unspecified video terms.",
    ),
    DatasetInfo(
        "valen-eval-game",
        "Valen-Team/Valen-Eval-Game",
        ("image",),
        ("choice",),
        ("solver_tie",),
        "Apache-2.0, generated Sokoban boards and solver supervision.",
    ),
    DatasetInfo(
        "jev-ocr-bench",
        "openbmb/JevOCRBench",
        ("image",),
        ("noul",),
        ("hard",),
        "OmniDocBench noncommercial research, ODC-BY-1.0 and other source terms.",
    ),
    DatasetInfo(
        "jsonl",
        "local JSONL",
        ("text", "image", "video"),
        _TYPES,
        ("hard", "human_soft", "teacher_soft", "solver_tie"),
        "User-supplied terms; General-5k has Apache-2.0 and upstream asset terms.",
    ),
)


class DatasetRegistry:
    @staticmethod
    def list():
        return _CATALOGUE

    @staticmethod
    def get(name):
        for info in _CATALOGUE:
            if info.name == name:
                return info
        raise ValueError(f"unknown dataset {name!r}; see --list-datasets")


def load_dataset_samples(
    name, *, subsets=None, split=None, dataset_dir=None, revision="main", limit=None
):
    """Validate every state, retaining at most the requested source-order prefix."""
    from ..schema import validate_slice_tags
    from .base import Source, location, nonblank, require

    require(
        limit is None or (type(limit) is int and limit >= 0), "invalid sample limit"
    )
    info = DatasetRegistry.get(name)
    adapter = import_module(f".{name.replace('-', '_')}", __name__).Adapter()
    subsets, split = adapter.selection(subsets, split)
    source = Source(
        name,
        None if name == "jsonl" else info.source,
        dataset_dir,
        revision,
        subsets,
        split,
        info.license_notes,
    )
    samples = []
    seen = set()
    available_questions = 0
    for sample in adapter.load(source, subsets, split):
        with location(source.position):
            require(
                sample.sample_id not in seen,
                f"duplicate sample ID {sample.sample_id!r}",
            )
            for key in ("group_id", "family_id", "perturbation"):
                value = getattr(sample, key)
                if value is not None:
                    nonblank(value, key)
            validate_slice_tags(sample.slice_tags)
            for qid, tags in sample.question_tags.items():
                with location(f"question {qid}"):
                    validate_slice_tags(tags)
        seen.add(sample.sample_id)
        available_questions += len(sample.questions)
        if limit is None or len(samples) < limit:
            samples.append(sample)
    source.metadata["available_samples"] = len(seen)
    source.metadata["_local_inputs"] = sorted(str(p) for p in source.local_inputs)
    source.metadata["available_questions"] = available_questions
    return samples, source.metadata
