"""Hand-computed scoring, semantic alignment and gate oracles for System One."""

import json
import math

import pytest

from vllm_jev.eval.cli import main
from vllm_jev.eval.metrics import compute_metrics
from vllm_jev.eval.runner import (
    AccuracyEvalRunner,
    SideExecution,
    make_manifest,
    save_predictions,
)
from vllm_jev.eval.schema import EvalSample, WireOptions, validate_target
from vllm_jev.eval.transport import TransportResponse

pytestmark = pytest.mark.usefixtures("eval_offline")

NOUL = {"type": "noul", "instructions": "Is this true?"}
SCORE = {"type": "score", "criteria": ["low", "high"], "instructions": "Rate this."}
CHOICE = {
    "type": "choice",
    "criteria": {"a": "Red", "b": "Blue"},
    "instructions": "Pick a color.",
}


class AnswerSheet:
    def __init__(self, answers):
        self.answers = answers

    def health(self):
        return {"http_status": 200, "metadata": {}}

    def post_systemone(self, payload):
        return TransportResponse(body={"answers": self.answers}, http_status=200)


def capture(sample_id, observations, *, state="observation", **metadata):
    """Each qid supplies a definition, gold and predicted probabilities (None = missing)."""
    questions, targets, answers = {}, {}, {}
    for qid, (definition, gold, probabilities) in observations.items():
        questions[qid] = definition
        targets[qid] = validate_target(definition, gold)
        if probabilities is not None:
            kind = definition["type"]
            field = "noul" if kind == "noul" else "probabilities"
            answers[qid] = {"type": kind, field: probabilities}
    sample = EvalSample(sample_id, state, questions, targets, **metadata)
    return AccuracyEvalRunner().run([sample], AnswerSheet(answers), WireOptions())[0]


def test_accuracy_denominators_slices_and_four_calibration_cohorts():
    directions = {k: k.title() for k in ("up", "down", "left", "right")}
    action = {"type": "choice", "instructions": "Move.", "criteria": directions}
    solver = {
        "target_origin": "solver_tie",
        "probabilities": {"up": 0.5, "down": 0, "left": 0.5, "right": 0},
    }
    teacher = {
        "target_origin": "teacher_soft",
        "probabilities": {"a": 1, "b": 0},
        "hard_label": "b",
    }
    ava = {
        "target_origin": "human_soft",
        "probabilities": {"0": 0.25, "1": 0.75},
        "exclude_from_hard_accuracy": True,
    }
    records = [
        capture(
            "board",
            {
                "decision": (NOUL, True, 0.75),
                "move": (action, solver, {"up": 0, "down": 0, "left": 1, "right": 0}),
            },
            slice_tags={"set": ["smoke", "game", "smoke"]},
        ),
        capture(
            "workflow",
            {
                "decision": (CHOICE, teacher, {"a": 1, "b": 0}),
                "missing": (NOUL, False, None),
            },
            slice_tags={"set": "smoke"},
        ),
        capture(
            "picture",
            {
                "decision": (SCORE, ava, {"0": 0.75, "1": 0.25}),
                "missing": (SCORE, ava, None),
            },
            question_tags={
                k: {"source": "ava_aesthetics"} for k in ("decision", "missing")
            },
        ),
    ]
    result = compute_metrics(records, "jsonl")
    assert result["summary"] == {
        "sample_count": 3,
        "samples_with_failures": 2,
        "question_count": 6,
        "valid_questions": 4,
        "failed_questions": 2,
        "question_coverage": 4 / 6,
        "failure_rate": 2 / 6,
    }
    accuracy = result["accuracy"]
    assert (accuracy["correct"], accuracy["eligible"], accuracy["valid"]) == (2, 4, 3)
    assert accuracy["accuracy_on_total"] == 2 / 4
    assert accuracy["accuracy_on_valid"] == 2 / 3
    # The solver's second positive-mass action earns credit without a hard label.
    assert accuracy["choice"]["target_support"]["accuracy_on_valid"] == 1 / 2
    assert accuracy["choice"]["top1"]["eligible"] == 1
    assert accuracy["choice"]["top1"]["correct"] == 0
    assert accuracy["score"]["top1"]["eligible"] == 0
    assert result["failures"]["samples_by_reason"] == {"missing_answer": 2}
    smoke = result["slices"]["set"]["smoke"]
    assert (smoke["summary"]["question_count"], smoke["accuracy"]["correct"]) == (4, 2)
    image = result["slices"]["source"]["ava_aesthetics"]
    assert image["summary"]["question_count"] == 2
    assert image["summary"]["failed_questions"] == 1
    assert image["accuracy"]["accuracy_on_total"] is None
    assert image["calibration"]["human_soft"]["valid"] == 1

    cohorts = result["calibration"]
    assert {k: (v["eligible"], v["valid"]) for k, v in cohorts.items()} == {
        "hard": (2, 1),
        "teacher_soft": (1, 1),
        "human_soft": (2, 1),
        "solver_tie": (1, 1),
    }
    assert cohorts["hard"]["brier"] == 2 * (0.75 - 1) ** 2
    assert cohorts["hard"]["nll"] == pytest.approx(-math.log(0.75))
    assert cohorts["hard"]["ece"] == 0.25
    entropy_quarter = -0.25 * math.log2(0.25) - 0.75 * math.log2(0.75)
    human = cohorts["human_soft"]
    assert human["brier"] == 0.5
    assert human["ce"] == pytest.approx(-0.25 * math.log(0.75) - 0.75 * math.log(0.25))
    assert human["kl"] == pytest.approx(0.5 * math.log(3))
    assert human["js"] == pytest.approx(1 - entropy_quarter)
    assert human["tv"] == human["mae"] == human["rmse"] == 0.5
    # One-hot teacher data retains its origin even when a separate decision disagrees.
    for metric in ("brier", "ce", "kl", "js", "tv"):
        assert cohorts["teacher_soft"][metric] == 0
    assert cohorts["solver_tie"]["brier"] == cohorts["solver_tie"]["tv"] == 0.5
    assert cohorts["solver_tie"]["js"] == pytest.approx(entropy_quarter - 0.5)
    for origin in ("teacher_soft", "human_soft", "solver_tie"):
        assert "ece" not in cohorts[origin]


def test_solver_support_awards_both_optimal_moves_only():
    directions = ["up", "down", "left", "right"]
    question = {
        "type": "choice",
        "instructions": "Move.",
        "criteria": {k: k for k in directions},
    }
    gold = {
        "target_origin": "solver_tie",
        "probabilities": {"up": 0.125, "down": 0, "left": 0.875, "right": 0},
    }
    records = [
        capture(
            move,
            {"action": (question, gold, {k: float(k == move) for k in directions})},
        )
        for move in directions
    ]
    metrics = compute_metrics(records, "valen-eval-game")["accuracy"]
    assert metrics["accuracy_on_total"] == metrics["accuracy_on_valid"] == 0.5
    support = metrics["choice"]["target_support"]
    assert support["correct"] == 2
    assert support["eligible"] == support["valid"] == 4
    assert metrics["choice"]["top1"]["eligible"] == 0


def test_choice_macro_f1_scopes_identical_labels_to_their_workflow():
    # Workflow X sees two a -> a. Workflow Y sees one b -> a. The three
    # task-local class F1s are 1, 0, 0. Pooling tasks would incorrectly give 0.4.
    records = [
        capture(
            str(i),
            {"q0": (CHOICE, gold, {"a": 1, "b": 0})},
            slice_tags={"workflow": workflow},
        )
        for i, (workflow, gold) in enumerate([("X", "a"), ("X", "a"), ("Y", "b")])
    ]
    choice = compute_metrics(records, "typed-decisions")["accuracy"]["choice"]
    assert choice["macro_f1_classes"] == 3
    assert choice["macro_f1"] == 1 / 3


def test_tied_auroc_and_operating_threshold():
    record = capture(
        "binary",
        {
            "p1": (NOUL, True, 0.5),
            "p2": (NOUL, True, 0.75),
            "n1": (NOUL, False, 0.25),
            "n2": (NOUL, False, 0.75),
        },
    )
    default = compute_metrics([record], "jsonl")
    strict = compute_metrics([record], "jsonl", noul_threshold=0.75)
    # Of four positive/negative comparisons, two win and one ties.
    for report in (default, strict):
        assert report["accuracy"]["noul"]["auroc"] == 2.5 / 4
    assert default["accuracy"]["noul"]["f1"] == 4 / 5
    assert default["accuracy"]["noul"]["balanced_accuracy"] == 3 / 4
    assert (
        strict["accuracy"]["noul"]["f1"]
        == strict["accuracy"]["noul"]["balanced_accuracy"]
        == 0.5
    )
    assert default["calibration"] == strict["calibration"]


def test_expected_score_tied_ranks_and_first_maximal_level():
    observations = {}
    # Centered average ranks are (-1.5,0,0,1.5) and (-1.5,0,1.5,0).
    for i, (p, y) in enumerate([(0, 0), (0.5, 0.5), (0.5, 1), (1, 0.5)]):
        target = {"target_origin": "human_soft", "probabilities": {"0": 1 - y, "1": y}}
        if i == 1:
            target["hard_label"] = "0"
        observations[str(i)] = SCORE, target, {"1": p, "0": 1 - p}
    result = compute_metrics([capture("scores", observations)], "jsonl")["accuracy"][
        "score"
    ]
    assert result["top1"]["correct"] == result["top1"]["eligible"] == 1
    assert result["score_count"] == 4
    assert result["mae"] == 0.25
    assert result["rmse"] == pytest.approx(math.sqrt(0.125))
    assert result["spearman"] == 0.5


def test_hard_reliability_bin_edges_empty_means_and_nll_clamp():
    record = capture(
        "bins",
        {
            "tie": (NOUL, True, 0.5),
            "wrong": (NOUL, False, 0.75),
            "certain": (NOUL, True, 1),
            "zero": (NOUL, True, 0),
        },
    )
    hard = compute_metrics([record], "jsonl", ece_bins=4, noul_threshold=0.8)[
        "calibration"
    ]["hard"]
    expected = [
        (0, 0.25, 0, None, None, 0),
        (0.25, 0.5, 0, None, None, 0),
        (0.5, 0.75, 1, 1, 0.5, 1 / 8),
        (0.75, 1, 3, 1 / 3, 11 / 12, 7 / 16),
    ]
    assert len(hard["bins"]) == len(expected)
    for row, values in zip(hard["bins"], expected):
        keys = (
            "lower",
            "upper",
            "count",
            "mean_correct",
            "mean_confidence",
            "contribution",
        )
        assert tuple(row[k] for k in keys) == pytest.approx(values)
    assert hard["ece"] == pytest.approx(9 / 16)
    assert hard["brier"] == 29 / 32
    assert hard["nll"] == pytest.approx(
        -(math.log(0.5) + math.log(0.25) + math.log(1e-12)) / 4
    )


def test_only_soft_log_metrics_clip_and_renormalize_zero_mass():
    question = {**SCORE, "criteria": ["low", "medium", "high"]}
    gold = {"target_origin": "teacher_soft", "probabilities": {"0": 0, "1": 1, "2": 0}}
    # Level 1 needs epsilon for the log. Level 2 has zero gold mass and stays zero.
    record = capture("zero", {"rating": (question, gold, {"0": 1, "1": 0, "2": 0})})
    cohort = compute_metrics([record], "jsonl")["calibration"]["teacher_soft"]
    expected = -math.log(1e-12 / (1 + 1e-12))
    assert cohort["ce"] == pytest.approx(expected, abs=1e-14, rel=0)
    assert cohort["kl"] == pytest.approx(expected, abs=1e-14, rel=0)
    assert cohort["brier"] == 2
    assert cohort["tv"] == cohort["js"] == 1


def test_undefined_metrics_are_json_null():
    observations = {
        "only_negative": (NOUL, False, 0),
        "score1": (SCORE, "0", {"0": 1, "1": 0}),
        "score2": (SCORE, "1", {"0": 1, "1": 0}),
    }
    report = json.loads(
        json.dumps(
            compute_metrics([capture("constant", observations)], "jsonl"),
            allow_nan=False,
        )
    )
    assert report["accuracy"]["noul"]["f1"] == 0
    assert report["accuracy"]["noul"]["balanced_accuracy"] is None
    assert report["accuracy"]["noul"]["auroc"] is None
    assert report["accuracy"]["score"]["spearman"] is None
    assert report["calibration"]["solver_tie"]["js"] is None
    assert report["parity"] is None


def variant(family, subset, perturbation, order, p_first, *, gold=0, **overrides):
    """Create a genuine prompt and fingerprint for one published presentation order."""
    intents = ["cash_withdrawal", "card_payment"]
    descriptions = ["Withdraw cash", "Pay by card"]
    labels = [intents[i] for i in order] if subset == "banking77" else ["a", "b"]
    mapping = {
        key: key if subset == "banking77" else str(i) for key, i in zip(labels, order)
    }
    question = {
        "type": "choice",
        "instructions": "Choose the action.",
        "criteria": {key: descriptions[i] for key, i in zip(labels, order)},
    }
    probabilities = (
        None if p_first is None else dict(zip(labels, [p_first, 1 - p_first]))
    )
    metadata = {
        "family_id": family,
        "perturbation": perturbation,
        "n_options": 2,
        "option_order": order,
        "option_ids": {"q0": mapping},
        "slice_tags": {"slice": subset},
    }
    return capture(
        f"{family}:{perturbation}",
        {"q0": (question, labels[order.index(gold)], probabilities)},
        **{**metadata, **overrides},
    )


@pytest.mark.parametrize(
    "subset, p_first, flip, distance",
    [
        ("medmcqa", 0.75, 1, 0.5),  # a -> a selects the opposite source option
        ("scienceqa_text", 0.25, 0, 0),  # a -> b still selects source option 0
        ("banking77", 0.125, 0, 0.125),  # different order, same stable intent key
    ],
)
def test_semantically_aligned_decision_and_total_variation(
    subset, p_first, flip, distance
):
    records = [
        variant("twin", subset, "none", [0, 1], 0.75),
        variant("twin", subset, "permuted", [1, 0], p_first),
    ]
    report = compute_metrics(records, "leanmcp-jevbench")
    assert report["robustness"]["option_order"] == {
        "candidate_family_count": 1,
        "family_count": 1,
        "excluded_count": 0,
        "excluded_by_reason": {},
        "agreement_count": 1 - flip,
        "flip_count": flip,
        "agreement_rate": 1 - flip,
        "flip_rate": flip,
        "mean_tv_distance": distance,
        "max_tv_distance": distance,
    }
    assert report["accuracy"]["correct"] == 2 - flip


@pytest.mark.parametrize(
    "reason, subset, order, p_first, metadata",
    [
        ("failed_answer", "medmcqa", [1, 0], None, {}),
        (
            "invalid_mapping",
            "medmcqa",
            [1, 0],
            0.25,
            {"option_ids": {"q0": {"a": "0", "b": "0"}}},
        ),
        ("unchanged_order", "medmcqa", [0, 1], 0.75, {}),
        # Metadata claims the baseline order even though the intent order changed.
        ("inconsistent_mapping", "banking77", [1, 0], 0.25, {"option_order": [0, 1]}),
        (
            "inconsistent_input",
            "medmcqa",
            [1, 0],
            0.25,
            {"state": "different observation"},
        ),
        ("inconsistent_target", "medmcqa", [1, 0], 0.25, {"gold": 1}),
    ],
)
def test_invalid_twins_have_an_exclusion_reason(
    reason, subset, order, p_first, metadata
):
    records = [
        variant("family", subset, "none", [0, 1], 0.75),
        variant("family", subset, "permuted", order, p_first, **metadata),
    ]
    report = compute_metrics(records, "leanmcp-jevbench")
    robust = report["robustness"]["option_order"]
    assert robust["candidate_family_count"] == robust["excluded_count"] == 1
    assert robust["family_count"] == 0
    assert robust["excluded_by_reason"] == {reason: 1}
    for metric in (
        "agreement_rate",
        "flip_rate",
        "mean_tv_distance",
        "max_tv_distance",
    ):
        assert robust[metric] is None
    assert report["accuracy"]["eligible"] == 2


def test_robustness_averages_only_complete_unambiguous_families():
    original = variant("duplicate", "medmcqa", "none", [0, 1], 0.75)
    records = [
        variant("flipped", "medmcqa", "none", [0, 1], 0.75),
        variant("flipped", "medmcqa", "permuted", [1, 0], 0.75),
        variant("stable", "medmcqa", "none", [0, 1], 0.75),
        variant("stable", "medmcqa", "permuted", [1, 0], 0.25),
        variant("missing", "medmcqa", "none", [0, 1], 0.75),
        original,
        {**original, "sample_id": "second-original"},
        variant("duplicate", "medmcqa", "permuted", [1, 0], 0.25),
    ]
    robust = compute_metrics(records, "leanmcp-jevbench")["robustness"]["option_order"]
    assert robust["candidate_family_count"] == 4
    assert robust["excluded_by_reason"] == {"missing_twin": 1, "duplicate_variant": 1}
    assert robust["excluded_count"] == robust["family_count"] == 2
    assert robust["agreement_rate"] == robust["flip_rate"] == 0.5
    assert robust["mean_tv_distance"] == 0.25
    assert robust["max_tv_distance"] == 0.5


# Each declared cutoff comes from the four-qid candidate/reference fixture below.
GATES = [
    ("--min-accuracy", "accuracy.accuracy_on_total", 1 / 3, "accuracy.eligible", 3),
    ("--max-failure-rate", "summary.failure_rate", 1 / 4, "summary.question_count", 4),
    ("--max-ece", "calibration.hard.ece", 1 / 4, "calibration.hard.valid", 2),
    ("--max-brier", "calibration.hard.brier", 5 / 8, "calibration.hard.valid", 2),
    ("--max-flip-rate", "parity.flip_rate", 1 / 2, "parity.both_valid", 2),
    ("--max-prob-diff", "parity.max_abs_prob_diff", 1 / 2, "parity.both_valid", 2),
]


def save_gate_input(path, side, empty):
    if empty:
        records = []
    else:
        human = {
            "target_origin": "human_soft",
            "probabilities": {"true": 0.5, "false": 0.5},
        }
        probabilities = (
            [0.75, 0.75, None, 0.5]
            if side == "candidate"
            else [0.25, 0.625, 0.375, None]
        )
        observations = {
            str(i): (NOUL, gold, p)
            for i, (gold, p) in enumerate(
                zip((True, False, True, human), probabilities)
            )
        }
        records = [capture("shared", observations)]
    # Use the same validated v1 records and manifest consumed by the replay CLI.
    run = SideExecution(server={}, wire={"media_format": "messages"}, results=records)
    manifest = make_manifest(
        side, {"name": "jsonl"}, run, {"noul_threshold": 0.5, "ece_bins": 4}
    )
    save_predictions(path, manifest, records)


@pytest.mark.parametrize(
    "cutoff, expected_exit",
    [("equal", 0), ("looser", 0), ("stricter", 2), ("empty", 2)],
)
@pytest.mark.parametrize("flag, path, value, cohort, count", GATES)
def test_gate_binds_to_unrounded_metric_and_cohort(
    tmp_path, cutoff, expected_exit, flag, path, value, cohort, count
):
    candidate = tmp_path / "candidate.jsonl"
    reference = tmp_path / "reference.jsonl"
    report = tmp_path / "report.json"
    empty = cutoff == "empty"
    save_gate_input(candidate, "candidate", empty)
    save_gate_input(reference, "reference", empty)
    threshold = value
    if cutoff in ("looser", "stricter"):
        # Move one ULP across the gate, preserving its displayed rounded value.
        strict_direction = math.inf if flag == "--min-accuracy" else -math.inf
        threshold = math.nextafter(
            value, strict_direction if cutoff == "stricter" else -strict_direction
        )
    assert (
        main(
            [
                "--predictions",
                str(candidate),
                "--compare-predictions",
                str(reference),
                "--report-json",
                str(report),
                flag,
                str(threshold),
            ]
        )
        == expected_exit
    )
    (gate,) = json.loads(report.read_text(encoding="utf-8"))["gates"]
    assert gate["flag"] == flag
    assert gate["metric_path"] == path
    assert gate["cohort"] == cohort
    assert gate["count"] == (0 if empty else count)
    assert gate["observed"] == (None if empty else value)
    assert gate["comparison"] == (">=" if flag == "--min-accuracy" else "<=")
    assert gate["threshold"] == threshold
    assert gate["passed"] is (expected_exit == 0)
    if empty:
        assert "insufficient" in gate["reason"].lower()
