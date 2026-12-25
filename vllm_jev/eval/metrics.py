"""Question-weighted metrics for canonical live or replayed execution records."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from functools import cached_property
from itertools import groupby
from typing import Any

from .schema import validate_input_fingerprints, validate_slice_tags

Record = dict[str, Any]
ORIGINS = ("hard", "human_soft", "teacher_soft", "solver_tie")
POSITIONAL_SLICES = {"medmcqa", "medqa_usmle", "mmlu_pro", "scienceqa_text"}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _mean(values):
    return _ratio(math.fsum(values), len(values))


def _expected(probabilities):
    return math.fsum(int(k) * p for k, p in probabilities.items())


def _js(p, y):
    # 2*x/(x+y) avoids underflow of a subnormal midpoint.
    def terms(x, other):
        return (
            value * math.log2(2 * value / (value + other[k]))
            for k, value in x.items()
            if value
        )

    divergence = (math.fsum(terms(p, y)) + math.fsum(terms(y, p))) / 2
    # The two KL sums can cancel to a few ulps below zero for near-identical vectors.
    return min(1.0, max(0.0, divergence))


def _distribution_metrics(p, y):
    # Clip only coordinates with positive target mass, and only for CE and KL.
    r = {k: max(value, 1e-12) if y[k] else value for k, value in p.items()}
    mass = math.fsum(r.values())
    ce = -math.fsum(y[k] * math.log(r[k] / mass) for k in y if y[k])
    kl = math.fsum(y[k] * math.log(y[k] / (r[k] / mass)) for k in y if y[k])
    return {
        "ce": ce,
        "kl": max(0.0, kl),
        "tv": math.fsum(abs(p[k] - y[k]) for k in y) / 2,
        "js": _js(p, y),
    }


class _Question:
    """One expected question. Failed questions retain the same target and identity."""

    def __init__(
        self, dataset: str | Record, sample: Record, question: Record, threshold: float
    ):
        self.dataset = dataset["name"] if isinstance(dataset, dict) else dataset
        self.source = dataset.get("source") if isinstance(dataset, dict) else None
        self.sample = sample
        self.question = question
        self.sample_id = self.sample["sample_id"]
        self.qid = self.question["question_id"]
        self.identity = (self.sample_id, self.qid)
        self.kind = self.question["definition"]["type"]
        self.tags = {
            **validate_slice_tags(sample.get("slice_tags", {})),
            **validate_slice_tags(question.get("slice_tags", {})),
            "type": self.kind,
        }
        self.labels = self.question["labels"]
        self.target = self.question["target"]
        self.gold = self.target.get("hard_label")
        self.accepted = self.target.get("accepted_labels") or []
        self.origin = self.target["target_origin"]
        self.y = self.target["probabilities"]
        self.eligible = not self.target.get("exclude_from_hard_accuracy", False) and (
            self.gold is not None or bool(self.accepted)
        )
        prediction = self.question["prediction"]
        self.valid = prediction is not None
        self.p = prediction["probabilities"] if self.valid else None
        self.top = self.decision = None
        if self.valid:
            if self.kind == "noul":
                self.top = "true" if self.p["true"] >= 0.5 else "false"
                self.decision = "true" if self.p["true"] >= threshold else "false"
            else:
                self.top = (
                    prediction["choice"]
                    if self.kind == "choice"
                    else max(self.labels, key=self.p.__getitem__)
                )
                self.decision = self.top
        self.correct = self.valid and (
            self.decision in self.accepted
            if self.accepted
            else self.decision == self.gold
        )

    @cached_property
    def brier(self):
        return math.fsum((self.p[k] - self.y[k]) ** 2 for k in self.labels)

    @cached_property
    def soft_metrics(self):
        return _distribution_metrics(self.p, self.y)

    @cached_property
    def score_pair(self):
        return _expected(self.p), _expected(self.y)


def _questions(records, dataset, threshold):
    items = []
    seen = set()
    for sample in records:
        sid = sample["sample_id"]
        if sid in seen:
            raise ValueError(f"duplicate sample ID {sid!r}")
        seen.add(sid)
        qids = set()
        for question in sample["questions"]:
            item = _Question(dataset, sample, question, threshold)
            if item.qid in qids:
                raise ValueError(f"duplicate question {item.identity!r}")
            qids.add(item.qid)
            items.append(item)
    return items


def _summary(items):
    valid = sum(i.valid for i in items)
    failed_samples = {i.sample_id for i in items if not i.valid}
    return {
        "sample_count": len({i.sample_id for i in items}),
        "samples_with_failures": len(failed_samples),
        "question_count": len(items),
        "valid_questions": valid,
        "failed_questions": len(items) - valid,
        "question_coverage": _ratio(valid, len(items)),
        "failure_rate": _ratio(len(items) - valid, len(items)),
    }


def _credit(items, *, hard_label=False):
    valid = sum(i.valid for i in items)
    if hard_label:
        correct = sum(i.valid and i.decision == i.gold for i in items)
    else:
        correct = sum(i.correct for i in items)
    return {
        "eligible": len(items),
        "valid": valid,
        "correct": correct,
        "accuracy_on_total": _ratio(correct, len(items)),
        "accuracy_on_valid": _ratio(correct, valid),
    }


def _ranks(values):
    ranks = [0.0] * len(values)
    first = 1
    for _, indices in groupby(
        sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__
    ):
        tied = list(indices)
        midpoint = first + (len(tied) - 1) / 2
        for index in tied:
            ranks[index] = midpoint
        first += len(tied)
    return ranks


def _spearman(pairs):
    if len(pairs) < 2:
        return None
    x, y = map(_ranks, zip(*pairs))
    center = (len(pairs) + 1) / 2
    xx = math.fsum((v - center) ** 2 for v in x)
    yy = math.fsum((v - center) ** 2 for v in y)
    xy = math.fsum((a - center) * (b - center) for a, b in zip(x, y))
    return _ratio(xy, math.sqrt(xx * yy))


def _score_errors(pairs):
    errors = [abs(p - y) for p, y in pairs]
    return {
        "score_count": len(pairs),
        "mae": _mean(errors),
        "rmse": math.sqrt(math.fsum(e * e for e in errors) / len(errors))
        if errors
        else None,
    }


def _noul_metrics(items):
    valid = [i for i in items if i.valid and i.gold is not None]
    positive = sum(i.gold == "true" for i in valid)
    negative = len(valid) - positive
    tp = sum(i.decision == i.gold == "true" for i in valid)
    tn = sum(i.decision == i.gold == "false" for i in valid)
    errors = len(valid) - tp - tn
    f1 = _ratio(2 * tp, 2 * tp + errors)
    balanced = auc = None
    if positive and negative:
        balanced = (tp / positive + tn / negative) / 2
        ranks = _ranks([i.p["true"] for i in valid])
        rank_sum = math.fsum(r for r, i in zip(ranks, valid) if i.gold == "true")
        auc = (rank_sum - positive * (positive + 1) / 2) / (positive * negative)
    return {
        **_credit(items),
        "single_label_valid": len(valid),
        "positives": positive,
        "negatives": negative,
        "f1": (f1 or 0.0) if valid else None,
        "balanced_accuracy": balanced,
        "auroc": auc,
    }


def _choice_metrics(items):
    single = [i for i in items if i.gold is not None]
    denominator = Counter()
    tp = Counter()
    for item in single:
        if item.valid:
            task_tag = item.tags.get(
                "workflow", item.tags.get("subset", item.tags.get("slice"))
            )
            task = (item.dataset, _scope_key(task_tag), item.qid)
            denominator[task, item.gold] += 1
            denominator[task, item.decision] += 1
            if item.gold == item.decision:
                tp[task, item.gold] += 1
    return {
        "top1": _credit(single, hard_label=True),
        "target_support": _credit([i for i in items if i.accepted]),
        "macro_f1_classes": len(denominator),
        "macro_f1": _mean([2 * tp[k] / count for k, count in denominator.items()]),
    }


def _accuracy(items):
    eligible = [i for i in items if i.eligible]
    by_kind = defaultdict(list)
    for item in eligible:
        by_kind[item.kind].append(item)
    pairs = [i.score_pair for i in items if i.kind == "score" and i.valid]
    return {
        **_credit(eligible),
        "choice": _choice_metrics(by_kind["choice"]),
        "noul": _noul_metrics(by_kind["noul"]),
        "score": {
            "top1": _credit(
                [i for i in by_kind["score"] if i.gold is not None], hard_label=True
            ),
            **_score_errors(pairs),
            "spearman": _spearman(pairs),
        },
    }


def _hard_calibration(items, bin_count):
    valid = [i for i in items if i.valid]
    confidences = [[] for _ in range(bin_count)]
    successes = [0] * bin_count
    for item in valid:
        confidence = max(item.p.values())
        index = min(bin_count - 1, int(bin_count * confidence))
        confidences[index].append(confidence)
        successes[index] += item.top == item.gold
    bins = []
    for index, values in enumerate(confidences):
        count = len(values)
        confidence = _mean(values)
        correct = _ratio(successes[index], count)
        bins.append(
            {
                "lower": index / bin_count,
                "upper": (index + 1) / bin_count,
                "count": count,
                "mean_correct": correct,
                "mean_confidence": confidence,
                "contribution": count / len(valid) * abs(correct - confidence)
                if count
                else 0.0,
            }
        )
    return {
        "eligible": len(items),
        "valid": len(valid),
        "brier": _mean([i.brier for i in valid]),
        "nll": _mean([-math.log(max(i.p[i.gold], 1e-12)) for i in valid]),
        "ece": math.fsum(b["contribution"] for b in bins) if valid else None,
        "bins": bins,
    }


def _calibration(items, bin_count):
    buckets = defaultdict(list)
    for item in items:
        buckets[item.origin].append(item)
    result = {"hard": _hard_calibration(buckets["hard"], bin_count)}
    for origin in ORIGINS[1:]:
        bucket = buckets[origin]
        valid = [i for i in bucket if i.valid]
        result[origin] = {
            "eligible": len(bucket),
            "valid": len(valid),
            "brier": _mean([i.brier for i in valid]),
            **{
                k: _mean([i.soft_metrics[k] for i in valid])
                for k in ("ce", "kl", "tv", "js")
            },
            **_score_errors([i.score_pair for i in valid if i.kind == "score"]),
        }
    return result


def _failures(items):
    counts = Counter()
    affected = defaultdict(set)
    examples = {}
    for item in items:
        if not item.valid:
            error = item.question["error"]
            kind = error["kind"]
            counts[kind] += 1
            affected[kind].add(item.sample_id)
            if len(examples) < 50 or item.sample_id in examples:
                examples.setdefault(item.sample_id, []).append(
                    {
                        "question_id": item.qid,
                        "kind": kind,
                        "message": error["message"][:500],
                    }
                )
    return {
        "question_count": sum(counts.values()),
        "sample_count": len(set().union(*affected.values())),
        "by_reason": dict(sorted(counts.items())),
        "samples_by_reason": {k: len(v) for k, v in sorted(affected.items())},
        "examples": [{"sample_id": k, "errors": v} for k, v in examples.items()],
    }


def _slice_name(item):
    return _scope_key(item.tags.get("slice", item.tags.get("subset")))


def _scope_key(value):
    if isinstance(value, list):
        return frozenset(json.dumps(v, ensure_ascii=False) for v in value)
    return value if isinstance(value, str) else (type(value).__name__, value)


def _target_identity(item, mapping):
    """Compare the decision and distribution in the same label space."""
    target = item.target
    return (
        item.origin,
        target.get("exclude_from_hard_accuracy", False),
        mapping[item.gold] if item.gold is not None else None,
        frozenset(mapping[k] for k in item.accepted),
        {mapping[k]: value for k, value in item.y.items()},
    )


def _shared_definitions(item, *, semantic=False):
    rows = []
    for question in item.sample["questions"]:
        labels = question["labels"]
        definition = question["definition"]
        if semantic and question is item.question:
            ids = question["option_ids"]
            labels = sorted(ids.values())
            meanings = {ids[k]: v for k, v in definition["criteria"].items()}
            definition = {**definition, "criteria": meanings}
        rows.append((question["question_id"], labels, definition))
    return rows


def _published_order(item, baseline):
    order = item.sample.get("option_order")
    size = len(item.labels)
    if (
        type(item.sample.get("n_options")) is not int
        or item.sample["n_options"] != size
        or not isinstance(order, list)
        or len(order) != size
        or not all(type(i) is int for i in order)
        or sorted(order) != list(range(size))
        or (item is baseline and order != list(range(size)))
    ):
        return False
    mapping = item.question["option_ids"]
    if _slice_name(item) == "banking77":
        return all(mapping[k] == k for k in item.labels) and item.labels == [
            baseline.labels[i] for i in order
        ]
    letters = [chr(ord("a") + i) for i in range(size)]
    return set(item.labels) == set(letters) and all(
        str(mapping[k]) == str(order[index]) for index, k in enumerate(letters)
    )


def _family_exclusion(base, twin):
    if not base.valid or not twin.valid:
        return "failed_answer"
    original, reordered = [], []
    for item, ids in ((base, original), (twin, reordered)):
        mapping = item.question.get("option_ids")
        if not isinstance(mapping, dict) or set(mapping) != set(item.labels):
            return "invalid_mapping"
        ids.extend(mapping[k] for k in item.labels)
        if any(not isinstance(k, str) or not k.strip() for k in ids):
            return "invalid_mapping"
        if len(set(ids)) != len(ids):
            return "invalid_mapping"
    if set(original) != set(reordered):
        return "inconsistent_mapping"
    if base.dataset == "leanmcp-jevbench" and not all(
        _published_order(item, base) for item in (base, twin)
    ):
        return "inconsistent_mapping"
    if original == reordered:
        return "unchanged_order"
    fingerprint = base.question.get("family_input_sha256")
    if not fingerprint or fingerprint != twin.question.get("family_input_sha256"):
        return "inconsistent_input"

    if _shared_definitions(base, semantic=True) != _shared_definitions(
        twin, semantic=True
    ):
        return "inconsistent_input"
    if _target_identity(base, base.question["option_ids"]) != _target_identity(
        twin, twin.question["option_ids"]
    ):
        return "inconsistent_target"
    return None


def _robustness(items):
    families = defaultdict(list)
    for item in items:
        family = item.sample.get("family_id")
        if family is None or item.kind != "choice":
            continue
        category = _slice_name(item)
        known = item.dataset == "leanmcp-jevbench" and (
            category in POSITIONAL_SLICES or category == "banking77"
        )
        generic = item.dataset == "jsonl" and item.sample.get("perturbation")
        if known or generic:
            families[item.dataset, category, family, item.qid].append(item)
    excluded = Counter()
    agreements = 0
    distances = []
    for variants in families.values():
        counts = Counter(i.sample.get("perturbation") for i in variants)
        if any(n > 1 for n in counts.values()):
            excluded["duplicate_variant"] += 1
            continue
        if set(counts) - {"none", "permuted"}:
            excluded["invalid_variant"] += 1
            continue
        if len(counts) != 2:
            excluded["missing_twin"] += 1
            continue
        base, twin = sorted(variants, key=lambda i: i.sample["perturbation"])
        reason = _family_exclusion(base, twin)
        if reason:
            excluded[reason] += 1
            continue
        bm, tm = base.question["option_ids"], twin.question["option_ids"]
        reference = {tm[k]: p for k, p in twin.p.items()}
        distances.append(
            math.fsum(abs(p - reference[bm[k]]) for k, p in base.p.items()) / 2
        )
        agreements += bm[base.top] == tm[twin.top]
    n = len(distances)
    return {
        "option_order": {
            "candidate_family_count": len(families),
            "family_count": n,
            "excluded_count": sum(excluded.values()),
            "excluded_by_reason": dict(sorted(excluded.items())),
            "agreement_count": agreements,
            "flip_count": n - agreements,
            "agreement_rate": _ratio(agreements, n),
            "flip_rate": _ratio(n - agreements, n),
            "mean_tv_distance": _mean(distances),
            "max_tv_distance": max(distances, default=None),
        }
    }


def _slices(items, bin_count):
    groups = defaultdict(lambda: defaultdict(list))
    for item in items:
        for dimension, entry in item.tags.items():
            values = entry if isinstance(entry, list) else [entry]
            # A multi-valued tag includes the question once per distinct value.
            for key in {json.dumps(v, ensure_ascii=False) for v in values}:
                groups[dimension][key].append(item)
    slices = {}
    for dimension, values in sorted(groups.items()):
        # Keep ordinary text labels readable. If "null" and JSON null both occur,
        # use typed JSON labels across that dimension so no counts are overwritten.
        labels = {
            key: json.loads(key) if key.startswith('"') else key for key in values
        }
        if len(set(labels.values())) != len(labels):
            labels = {key: key for key in values}
        slices[dimension] = {
            labels[key]: {
                "summary": _summary(group),
                "accuracy": _accuracy(group),
                "calibration": _calibration(group, bin_count),
            }
            for key, group in sorted(values.items())
        }
    return slices


def _check_identity(candidate, reference, *, first_in_sample):
    def conflict(field):
        raise ValueError(f"conflicting {field} for question {candidate.identity!r}")

    if candidate.dataset != reference.dataset:
        conflict("datasets")
    if (
        candidate.dataset != "jsonl"
        and candidate.source
        and reference.source
        and (candidate.source != reference.source)
    ):
        conflict("published dataset sources")
    if first_in_sample and _shared_definitions(candidate) != _shared_definitions(
        reference
    ):
        conflict("ordered shared request definitions")
    a_ids = candidate.question.get("option_ids")
    b_ids = reference.question.get("option_ids")
    if a_ids is not None and b_ids is not None and a_ids != b_ids:
        conflict("semantic option IDs")
    identity = {k: k for k in candidate.labels}
    if _target_identity(candidate, identity) != _target_identity(reference, identity):
        conflict("targets")
    for item in (candidate, reference):
        validate_input_fingerprints(item.question)
    for field in ("input_sha256", "structure_sha256"):
        a, b = candidate.question.get(field), reference.question.get(field)
        if a is not None and b is not None and a != b:
            conflict(field)
    if not (
        candidate.question.get("input_sha256")
        and reference.question.get("input_sha256")
    ):
        # Structural hashes must be comparable when one side lacks media bytes.
        if not (
            candidate.question.get("structure_sha256")
            and reference.question.get("structure_sha256")
        ):
            raise ValueError(
                f"cannot compare question {candidate.identity!r} without "
                "structure_sha256 on both sides"
            )

        a = candidate.sample.get("media_provenance")
        b = reference.sample.get("media_provenance")
        if a is not None and b is not None:
            if not isinstance(a, list) or not isinstance(b, list):
                raise ValueError("media_provenance must be a list of media entries")
            if len(a) != len(b):
                conflict("media counts")
            for left, right in zip(a, b):
                if not isinstance(left, dict) or not isinstance(right, dict):
                    raise ValueError("media_provenance entries must be objects")
                for key in ("kind", "sha256", "num_frames"):
                    av, bv = left.get(key), right.get(key)
                    if key == "sha256" and isinstance(av, str) and isinstance(bv, str):
                        av, bv = av.lower(), bv.lower()
                    if av is not None and bv is not None and av != bv:
                        conflict("media " + key)


def _parity(candidate, reference, bins):
    left = {i.identity: i for i in candidate}
    right = {i.identity: i for i in reference}
    common = sorted(left.keys() & right.keys())
    counts = {
        "both_valid": 0,
        "candidate_only_failed": 0,
        "reference_only_failed": 0,
        "both_failed": 0,
        "unmatched_candidate": len(left.keys() - right.keys()),
        "unmatched_reference": len(right.keys() - left.keys()),
    }
    accuracy_delta_sum = accuracy_count = 0
    hard_candidate, hard_reference = [], []
    coordinate_diffs, tv_distances, js_values, score_diffs = [], [], [], []
    flips = []
    previous_sample = None
    for key in common:
        a, b = left[key], right[key]
        _check_identity(a, b, first_in_sample=a.sample_id != previous_sample)
        previous_sample = a.sample_id
        if a.eligible:
            accuracy_count += 1
            accuracy_delta_sum += int(a.correct) - int(b.correct)
        if a.valid and b.valid:
            counts["both_valid"] += 1
        else:
            if a.valid:
                counts["reference_only_failed"] += 1
            elif b.valid:
                counts["candidate_only_failed"] += 1
            else:
                counts["both_failed"] += 1
            continue
        diffs = [abs(a.p[k] - b.p[k]) for k in a.labels]
        coordinate_diffs.extend(diffs)
        tv = math.fsum(diffs) / 2
        tv_distances.append(tv)
        js = _js(a.p, b.p)
        js_values.append(js)
        if a.kind == "score":
            score_diffs.append(abs(a.score_pair[0] - b.score_pair[0]))
        if a.top != b.top:
            flips.append(
                {
                    "sample_id": a.sample_id,
                    "question_id": a.qid,
                    "candidate_decision": a.top,
                    "reference_decision": b.top,
                    "tv_distance": tv,
                    "js_divergence": js,
                    "max_abs_prob_diff": max(diffs),
                }
            )
        if a.origin == "hard":
            hard_candidate.append(a)
            hard_reference.append(b)
    n = counts["both_valid"]
    hc = _hard_calibration(hard_candidate, bins)
    hr = _hard_calibration(hard_reference, bins)
    flips.sort(key=lambda f: (-f["tv_distance"], f["sample_id"], f["question_id"]))
    coordinate_diffs.sort()
    coordinates = len(coordinate_diffs)
    return {
        **counts,
        "union_count": sum(counts.values()),
        "matched_count": len(common),
        "argmax_agreement_rate": _ratio(n - len(flips), n),
        "flip_count": len(flips),
        "flip_rate": _ratio(len(flips), n),
        "flips": flips[:50],
        "coordinate_count": coordinates,
        "mean_abs_prob_diff": _mean(coordinate_diffs),
        "p95_abs_prob_diff": coordinate_diffs[math.ceil(0.95 * coordinates) - 1]
        if coordinates
        else None,
        "max_abs_prob_diff": max(coordinate_diffs, default=None),
        "mean_tv_distance": _mean(tv_distances),
        "max_tv_distance": max(tv_distances, default=None),
        "mean_js_divergence": _mean(js_values),
        "score_pair_count": len(score_diffs),
        "mean_abs_expected_score_diff": _mean(score_diffs),
        "max_abs_expected_score_diff": max(score_diffs, default=None),
        "matched_accuracy_eligible": accuracy_count,
        "accuracy_delta": _ratio(accuracy_delta_sum, accuracy_count),
        "both_valid_hard": len(hard_candidate),
        "brier_delta": hc["brier"] - hr["brier"] if hard_candidate else None,
        "ece_delta": hc["ece"] - hr["ece"] if hard_candidate else None,
    }


def _side_metrics(items, ece_bins):
    return {
        "summary": _summary(items),
        "accuracy": _accuracy(items),
        "calibration": _calibration(items, ece_bins),
        "robustness": _robustness(items),
        "slices": _slices(items, ece_bins),
        "failures": _failures(items),
    }


def compute_metrics(
    results,
    dataset,
    *,
    reference_results=None,
    reference_dataset=None,
    noul_threshold=0.5,
    ece_bins=15,
):
    """Score complete expected-question records, optionally joining two executions."""
    if type(noul_threshold) not in (int, float) or not 0 <= noul_threshold <= 1:
        raise ValueError("noul threshold must be finite and in [0, 1]")
    if type(ece_bins) is not int or ece_bins < 1:
        raise ValueError("ECE bin count must be a positive integer")
    candidate = _questions(results, dataset, noul_threshold)
    report = _side_metrics(candidate, ece_bins)
    report["parity"] = None
    if reference_results is not None:
        if reference_dataset is None:
            reference_dataset = dataset
        reference = _questions(reference_results, reference_dataset, noul_threshold)
        report["parity"] = {
            **_parity(candidate, reference, ece_bins),
            "reference": _side_metrics(reference, ece_bins),
        }
    return report


_GATE_PATHS = (
    ("min_accuracy", "accuracy.accuracy_on_total", "accuracy.eligible", ">="),
    ("max_failure_rate", "summary.failure_rate", "summary.question_count", "<="),
    ("max_ece", "calibration.hard.ece", "calibration.hard.valid", "<="),
    ("max_brier", "calibration.hard.brier", "calibration.hard.valid", "<="),
    ("max_flip_rate", "parity.flip_rate", "parity.both_valid", "<="),
    ("max_prob_diff", "parity.max_abs_prob_diff", "parity.both_valid", "<="),
)


def evaluate_gates(report, thresholds):
    """Bind each configured threshold to its specified cohort and unrounded value."""

    def lookup(path):
        value = report
        for key in path.split("."):
            value = value[key]
        return value

    gates = []
    for key, path, cohort, comparison in _GATE_PATHS:
        threshold = thresholds.get(key)
        if threshold is None:
            continue
        flag = "--" + key.replace("_", "-")
        if path.startswith("parity.") and report["parity"] is None:
            raise ValueError(f"{flag} requires a comparison")
        upper = 2 if key == "max_brier" else 1
        if type(threshold) not in (int, float) or not 0 <= threshold <= upper:
            raise ValueError(f"{flag} must be finite and in [0, {upper}]")
        value, count = lookup(path), lookup(cohort)
        if value is None:
            passed = False
            reason = f"Insufficient data because {cohort} is {count}."
        else:
            passed = value >= threshold if comparison == ">=" else value <= threshold
            if comparison == ">=":
                relation = "at or above" if passed else "below"
            else:
                relation = "at or below" if passed else "above"
            reason = f"{path} is {value!r}, {relation} the threshold of {threshold!r}."
        gates.append(
            {
                "flag": flag,
                "metric_path": path,
                "cohort": cohort,
                "count": count,
                "observed": value,
                "comparison": comparison,
                "threshold": threshold,
                "passed": passed,
                "reason": reason,
            }
        )
    return gates
