"""Logical evaluation inputs and their System One wire and artifact representations."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import lzma
import math
import re
import zipfile
import zlib
from collections import defaultdict, deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key[:100]!r}")
        result[key] = value
    return result


def _finite_float(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _validate_unicode(value):
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            key.encode("utf-8")
            _validate_unicode(item)
    elif isinstance(value, list):
        for item in value:
            _validate_unicode(item)


def strict_json_loads(data):
    result = json.loads(
        data,
        object_pairs_hook=_unique_pairs,
        parse_float=_finite_float,
        parse_constant=_finite_float,
    )
    # Python accepts lone escaped surrogates, which break UTF-8 capture later.
    if not isinstance(data, str) or "\\ud" in data or "\\uD" in data:
        _validate_unicode(result)
    return result


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def validate_slice_tags(tags):
    if not isinstance(tags, dict) or not all(_nonblank(key) for key in tags):
        raise ValueError("slice_tags must map nonblank dimension names to values")
    for key, value in tags.items():
        values = value if isinstance(value, list) else [value]
        for item in values:
            if item is None or type(item) in (str, int, bool):
                continue
            if type(item) is not float or not math.isfinite(item):
                raise ValueError(
                    f"slice dimension {key!r} requires finite JSON scalars"
                )
    return tags


def validate_definition(definition, *, fallback_descriptions=False):
    """Keep the model-visible fields, preserving the published criterion order."""
    if not isinstance(definition, dict) or not _nonblank(
        definition.get("instructions")
    ):
        raise ValueError("question requires nonblank instructions")
    kind = definition.get("type")
    result = {"type": kind, "instructions": definition["instructions"]}
    if "isolated" in definition:
        if kind != "score":
            raise ValueError("isolated applies only to score questions")
        if type(definition["isolated"]) is not bool:
            raise ValueError("score isolated must be boolean")
        result["isolated"] = definition["isolated"]
    criteria = definition.get("criteria")
    if kind == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("choice requires a nonempty criteria map")
        descriptions = {}
        for key, value in criteria.items():
            if not _nonblank(key):
                raise ValueError("choice IDs must be nonblank strings")
            if fallback_descriptions and (
                value is None or isinstance(value, str) and not value.strip()
            ):
                value = key
            if not _nonblank(value):
                raise ValueError(f"choice {key!r} requires a nonblank description")
            descriptions[key] = value
        result["criteria"] = descriptions
    elif kind == "score":
        if (
            not isinstance(criteria, list)
            or len(criteria) < 2
            or not all(_nonblank(level) for level in criteria)
        ):
            raise ValueError("score requires at least two nonblank ordered levels")
        result["criteria"] = list(criteria)
    elif kind == "noul":
        if criteria is not None:
            if (
                not isinstance(criteria, dict)
                or set(criteria) - {"false", "true"}
                or not all(_nonblank(value) for value in criteria.values())
            ):
                raise ValueError("noul rubrics must describe false or true")
            result["criteria"] = dict(criteria)
    else:
        raise ValueError("question type must be choice, score or noul")
    return result


def question_labels(definition):
    if definition["type"] == "noul":
        return ["false", "true"]
    if definition["type"] == "score":
        return [str(i) for i in range(len(definition["criteria"]))]
    return list(definition["criteria"])


def _probability(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("probability must be a finite number in [0,1]")
    return float(value)


def _distribution(labels, values, tolerance, *, stored=False):
    if not isinstance(values, dict) or set(values) != set(labels):
        raise ValueError("probability keys must match every class exactly")
    vector = {key: _probability(values[key]) for key in labels}
    mass = math.fsum(vector.values())
    if mass == 0 or abs(mass - 1) > tolerance:
        raise ValueError("probability mass must sum to one")
    if not stored:
        vector = {key: value / mass for key, value in vector.items()}
    return vector, mass


def _label(value, kind, labels):
    if kind == "noul" and type(value) is bool:
        value = "true" if value else "false"
    elif kind == "score" and type(value) is int:
        value = str(value)
    if not isinstance(value, str) or value not in labels:
        raise ValueError("target label is outside the question domain")
    return value


def validate_target(definition, entry, *, stored=False):
    """Validate independent gold decisions, distribution provenance and support."""
    labels = question_labels(definition)
    kind = definition["type"]
    required = {
        "hard_label",
        "probabilities",
        "accepted_labels",
        "target_origin",
        "exclude_from_hard_accuracy",
    }
    if stored and (not isinstance(entry, dict) or not required <= entry.keys()):
        raise ValueError("incomplete saved target")
    if not isinstance(entry, dict):
        entry = {"hard_label": entry}
    origin = entry.get("target_origin", "hard")
    hard = entry.get("hard_label")
    if hard is not None:
        hard = _label(hard, kind, labels)
    probabilities = entry.get("probabilities")
    if probabilities is not None:
        tolerance = 1e-12 if stored else len(labels) * 0.0000005 + 1e-8
        probabilities, _ = _distribution(
            labels, probabilities, tolerance, stored=stored
        )
    if origin == "hard":
        if probabilities is not None:
            positive = [key for key, value in probabilities.items() if value > 0]
            if len(positive) != 1 or hard is not None and hard != positive[0]:
                raise ValueError(
                    "hard target requires a consistent one-hot distribution"
                )
            hard = positive[0]
        if hard is None:
            raise ValueError("hard target needs a label or one-hot distribution")
        if probabilities is None:
            probabilities = {key: float(key == hard) for key in labels}
    elif origin not in ("human_soft", "teacher_soft", "solver_tie"):
        raise ValueError("unrecognized target_origin")
    elif probabilities is None:
        raise ValueError(f"{origin} requires a distribution")
    if origin == "solver_tie":
        accepted = [key for key in labels if probabilities[key] > 0]
        if kind != "choice" or hard is not None and hard not in accepted:
            raise ValueError("solver_tie requires choice gold within solver support")
    else:
        accepted = [] if hard is None else [hard]
    if "accepted_labels" in entry:
        supplied = entry["accepted_labels"]
        if not isinstance(supplied, list):
            raise ValueError("accepted_labels must be an array")
        if stored and not all(isinstance(label, str) for label in supplied):
            raise ValueError("saved accepted_labels must use canonical string labels")
        supplied = [_label(value, kind, labels) for value in supplied]
        if len(supplied) != len(accepted) or set(supplied) != set(accepted):
            raise ValueError("accepted_labels disagree with the target")
    excluded = entry.get("exclude_from_hard_accuracy", False)
    if type(excluded) is not bool:
        raise ValueError("exclude_from_hard_accuracy must be boolean")
    result = dict(
        target_origin=origin,
        probabilities=probabilities,
        hard_label=hard,
        accepted_labels=accepted,
        exclude_from_hard_accuracy=excluded,
    )
    # accepted_labels is a set; the exact support and uniqueness were checked above.
    if stored and any(
        entry[k] != v for k, v in result.items() if k != "accepted_labels"
    ):
        raise ValueError("saved target requires canonical labels and probabilities")
    return result


def _score_keys(definition, answer, protocol):
    """Return a raw key for every original level, in original scale order."""
    levels = definition["criteria"]
    indices = question_labels(definition)
    values = answer.get("probabilities")
    if not isinstance(values, dict) or len(values) != len(levels):
        raise ValueError("incomplete score probabilities")
    indexed = set(values) == set(indices)
    level_set = set(levels)
    unique_levels = len(level_set) == len(levels)
    described = unique_levels and set(values) == level_set
    legend = answer.get("legend")
    ordered_legend = indexed and isinstance(legend, list)
    if ordered_legend and len(legend) == len(indices):
        legend = dict(zip(indices, legend))
    legend_keys = None
    if isinstance(legend, dict) and set(legend) == set(values):
        if all(isinstance(v, str) for v in legend.values()):
            if unique_levels and set(legend.values()) == level_set:
                reverse = {description: key for key, description in legend.items()}
                legend_keys = [reverse[level] for level in levels]
            elif indexed and all(legend[i].startswith(f"{i}: ") for i in indices):
                descriptions = [
                    legend[i].removeprefix(f"{i}: ").strip() for i in indices
                ]
                if descriptions == levels:
                    legend_keys = indices
                elif unique_levels and set(descriptions) == level_set:
                    raise ValueError("score legend conflicts with criterion indices")
    if ordered_legend and legend_keys is not None and legend_keys != indices:
        raise ValueError("score legend conflicts with criterion indices")
    if indexed and described and indices != levels:
        evidence = []
        if legend_keys is not None:
            evidence.append(legend_keys)
        if protocol == "tiny_jev_marker":
            evidence.append(levels)
        elif protocol is not None and protocol not in (
            "text-only",
            "messages-image",
            "messages-video",
            "rsijev_text",
        ):
            evidence.append(indices)
        if not evidence or any(keys != evidence[0] for keys in evidence):
            raise ValueError("ambiguous score indices and level descriptions")
        return evidence[0]
    if indexed:
        if legend_keys is not None and legend_keys != indices:
            raise ValueError("score legend conflicts with criterion indices")
        return indices
    if described:
        if legend_keys is not None and legend_keys != levels:
            raise ValueError("score legend conflicts with level descriptions")
        return levels
    if legend_keys is not None:
        return legend_keys
    raise ValueError("score probabilities do not identify the original levels")


def normalize_answer(definition, answer, protocol=None):
    kind = definition["type"]
    if not isinstance(answer, dict) or answer.get("type") != kind:
        raise ValueError("missing answer or incorrect question type")
    labels = question_labels(definition)
    if kind == "noul":
        p = _probability(answer.get("noul"))
        return {"probabilities": {"false": 1 - p, "true": p}, "raw_mass": 1.0}
    raw = answer.get("probabilities")
    if kind == "score":
        keys = _score_keys(definition, answer, recognized_protocol(protocol))
        raw = {key: raw[source] for key, source in zip(labels, keys)}
    vector, mass = _distribution(labels, raw, len(labels) * 0.00005 + 1e-8)
    prediction = {"probabilities": vector, "raw_mass": mass}
    if kind == "choice":
        top = max(labels, key=raw.__getitem__)
        choice = answer.get("choice", top)
        if (
            not isinstance(choice, str)
            or choice not in raw
            or raw[top] - raw[choice] > 1e-7
        ):
            raise ValueError("declared choice conflicts with the probability maximum")
        prediction["choice"] = choice
    return prediction


def validate_prediction(definition, prediction):
    if not isinstance(prediction, dict):
        raise ValueError("saved prediction must be an object")
    labels = question_labels(definition)
    vector, _ = _distribution(
        labels, prediction.get("probabilities"), 1e-12, stored=True
    )
    mass = prediction.get("raw_mass")
    if (
        type(mass) not in (float, int)
        or not 0 < mass <= len(labels)
        or abs(mass - 1) > len(labels) * 0.00005 + 1e-8
        or max(vector.values()) * mass > 1 + 3e-16
        or definition["type"] == "noul"
        and mass != 1
    ):
        raise ValueError("invalid saved raw probability mass")
    choice = prediction.get("choice")
    if definition["type"] == "choice":
        if not isinstance(choice, str) or choice not in vector:
            raise ValueError("missing or invalid saved choice")
        if (max(vector.values()) - vector[choice]) * mass > 1e-7 + 3e-16:
            raise ValueError("saved choice conflicts with probability maximum")
    elif choice is not None:
        raise ValueError("only choice predictions may declare a choice")
    return {**prediction, "probabilities": vector}


class SampleFailure(ValueError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.media_provenance = None


@dataclass
class MediaAsset:
    kind: str
    reference: str
    source: Path | bytes | str | Callable[[], Path | bytes | str]
    num_frames: int | None = None
    sha256: str | None = None


@dataclass
class EvalSample:
    sample_id: str
    state: Any
    questions: dict[str, dict]
    targets: dict[str, dict]
    media: list[MediaAsset] = field(default_factory=list)
    group_id: str | None = None
    family_id: str | None = None
    perturbation: str | None = None
    option_order: list[int] | None = None
    slice_tags: dict = field(default_factory=dict)
    question_tags: dict = field(default_factory=dict)
    option_ids: dict[str, dict] = field(default_factory=dict)
    n_options: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class WireOptions:
    media_format: str = "messages"
    video_capable: bool = False
    strip_noul_criteria: bool = False
    extra_body: dict = field(default_factory=dict)
    protocol: str | None = None
    supports_images: bool | None = None
    supports_video: bool | None = None


class QuestionResult(TypedDict):
    question_id: str
    definition: dict
    labels: list[str]
    target: dict
    slice_tags: dict
    option_ids: dict | None
    input_sha256: str | None
    structure_sha256: str
    family_input_sha256: str | None
    prediction: dict | None
    error: dict | None


def validate_input_fingerprints(question):
    """Validate the identity available at the point a question succeeded or failed."""
    error = question.get("error")
    kind = error["kind"] if error is not None else None
    if kind in {
        "media_error",
        "invalid_media",
        "missing_media",
        "unsupported_modality",
        "unsupported_schema",
    }:
        required = "structure_sha256"
    else:
        required = "input_sha256"
    if question.get(required) is None:
        raise ValueError(f"{kind or 'successful prediction'} requires {required}")
    for name in ("input_sha256", "structure_sha256", "family_input_sha256"):
        digest = question.get(name)
        if digest is not None and (
            not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"invalid {name}")


class SampleExecutionResult(TypedDict):
    record_type: str
    sample_id: str
    ordinal: int
    group_id: str | None
    family_id: str | None
    perturbation: str | None
    option_order: list | None
    n_options: int | None
    slice_tags: dict
    metadata: dict
    media_provenance: list[dict]
    state_projection: str | None
    questions: list[QuestionResult]
    request_status: str
    http_status: int | None
    model: Any
    usage: Any
    internal_usage: Any
    elapsed_seconds: float | None
    server_metadata: Any


def validate_extra_body(value):
    if not isinstance(value, dict):
        raise ValueError("extra-body must be a JSON object")
    if {"state", "questions", "images", "videos", "media"} & value.keys():
        raise ValueError(
            "extra-body cannot replace state, questions, images, videos or media"
        )
    _json(value)
    return value


_SECRET = re.compile(
    r"authorization|^auth$|credential|password|passwd|secret|token$|"
    r"api.?key|cache.?salt|cookie",
    re.I,
)


def redact_overrides(value):
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _SECRET.search(key) else redact_overrides(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_overrides(item) for item in value]
    if isinstance(value, str):
        if value.startswith("data:"):
            return "[redacted]"
        return re.sub(r"(https?://)[^/?#\s]+@", r"\1[redacted]@", value)
    return value


@dataclass(frozen=True)
class _Occurrence:
    asset: MediaAsset
    frames: int | None
    position: tuple[int, int] | None


@dataclass
class PreparedSample:
    state: Any
    occurrences: list[_Occurrence]
    urls: list[str]
    digests: list[str]
    input_sha256: dict[str, str]
    family_input_sha256: dict[str, str | None]
    structure_sha256: dict[str, str]


def _frame_count(kind, frames):
    if kind not in ("image", "video"):
        raise ValueError("media must be image or video")
    if frames is None:
        return 8 if kind == "video" else None
    if (
        kind != "video"
        or type(frames) is not int
        or not 2 <= frames <= 16
        or frames % 2
    ):
        raise ValueError("video num_frames must be an even integer from 2 through 16")
    return frames


def _chat_messages(state):
    messages = state.get("messages") if isinstance(state, dict) else state
    if (
        isinstance(messages, list)
        and messages
        and all(isinstance(message, dict) and "role" in message for message in messages)
    ):
        return messages
    return None


def message_media_parts(state):
    """Yield positioned media references from wrapped or list-form chat states."""
    for i, message in enumerate(_chat_messages(state) or ()):
        if not _nonblank(message["role"]):
            raise ValueError("message role must be nonblank text")
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be text or an array of parts")
        for j, part in enumerate(content):
            if not isinstance(part, dict):
                raise ValueError("content part must be an object")
            key = part.get("type")
            if key in ("image_url", "video_url"):
                value = part.get(key)
                reference = value.get("url") if isinstance(value, dict) else None
                if not _nonblank(reference):
                    raise ValueError(f"missing URL in {key} message part")
                yield (i, j), reference, key[:-4], value.get("num_frames")


def _occurrences(sample):
    """Locate each media occurrence in the authored state, including repetitions."""
    assets = defaultdict(deque)
    for asset in sample.media:
        assets[asset.reference].append(asset)
    occurrences = []
    for position, reference, kind, frames in message_media_parts(sample.state):
        matches = assets.get(reference)
        if matches:
            # A manifest may bind a shared resource once, or supply a
            # distinct embedded image / frame count for each occurrence.
            asset = matches.popleft() if len(matches) > 1 else matches[0]
        else:
            if not reference.startswith("data:"):
                raise ValueError(f"missing media resolution for {kind}_url part")
            asset = MediaAsset(kind, reference, reference)
        if asset.kind != kind:
            raise ValueError("message part disagrees with media modality")
        if asset.num_frames is not None:
            frames = asset.num_frames
        occurrences.append(_Occurrence(asset, _frame_count(kind, frames), position))
    if occurrences:
        referenced = {o.asset.reference for o in occurrences}
        if assets.keys() - referenced:
            raise ValueError("ambiguous detached media alongside message references")
        return occurrences
    return [
        _Occurrence(asset, _frame_count(asset.kind, asset.num_frames), None)
        for asset in sample.media
    ]


def _read_media(asset):
    kind = asset.kind
    limit = (8 if kind == "image" else 16) * 1024**2
    declared_mime = None
    try:
        source = asset.source() if callable(asset.source) else asset.source
        if isinstance(source, bytes):
            raw = source
        elif isinstance(source, str) and source.startswith("data:"):
            header, separator, encoded = source.partition(",")
            if not separator or not header.endswith(";base64"):
                raise SampleFailure("invalid_media", "invalid base64 data URL")
            declared_mime = header[5:-7]
            if len(encoded) > 4 * ((limit + 2) // 3):
                raise SampleFailure("invalid_media", f"{kind} exceeds its byte limit")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise SampleFailure("invalid_media", "invalid media base64") from error
        else:
            with Path(source).open("rb") as stream:
                raw = stream.read(limit + 1)
    except FileNotFoundError as error:
        raise SampleFailure("missing_media", f"cannot read {kind} asset") from error
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error, lzma.LZMAError) as error:
        # Deferred asset readers can decode archive members directly.
        raise SampleFailure("media_error", f"cannot read {kind} asset") from error
    if len(raw) > limit:
        raise SampleFailure("invalid_media", f"{kind} exceeds its byte limit")
    digest = hashlib.sha256(raw).hexdigest()
    if asset.sha256 is not None and digest != asset.sha256.lower():
        raise ValueError("asset SHA-256 does not match the dataset manifest")
    if kind == "image" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif kind == "image" and raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif kind == "video" and raw[4:8] == b"ftyp":
        mime = "video/mp4"
    else:
        raise SampleFailure(
            "invalid_media", f"unrecognized or unsupported {kind} bytes"
        )
    if declared_mime is not None and declared_mime != mime:
        raise SampleFailure(
            "invalid_media", "data URL MIME type disagrees with its bytes"
        )
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}", digest


def _set_url(messages, occurrence, url):
    i, j = occurrence.position
    part = messages[i]["content"][j]
    value = part[occurrence.asset.kind + "_url"]
    value["url"] = url
    if occurrence.frames is not None:
        value["num_frames"] = occurrence.frames


def _logical_state(sample, occurrences, digests):
    # Remove representation-specific paths/data URLs. Keep other authored
    # message attributes and the effective sampling at each original position.
    state = deepcopy(sample.state)
    messages = _chat_messages(state)
    identities = []
    for occurrence, digest in zip(occurrences, digests):
        identities.append(
            [occurrence.position, occurrence.asset.kind, occurrence.frames, digest]
        )
        if occurrence.position is not None:
            _set_url(messages, occurrence, None)
    return [state, identities]


def _fingerprints(sample, logical_state, *, families=False):
    state_digest = hashlib.sha256(_json(logical_state).encode()).hexdigest()
    definitions = []
    for qid, question in sample.questions.items():
        kind = question["type"]
        criteria = question.get("criteria")
        if isinstance(criteria, dict):
            criteria = list(criteria.items())
        row = [qid, kind, question["instructions"], criteria]
        # Preserve v1 fingerprints for questions that omit the optional mode.
        if "isolated" in question:
            row.append(question["isolated"])
        definitions.append(row)
    ordinary, family = {}, {}
    for i, row in enumerate(definitions):
        qid, kind, instructions, criteria = row[:4]

        def digest(rows):
            value = [1, qid, state_digest, rows]
            return hashlib.sha256(_json(value).encode()).hexdigest()

        ordinary[qid] = digest(definitions)
        family[qid] = None
        if families and kind == "choice":
            mapping = sample.option_ids.get(qid)
            if (
                isinstance(mapping, dict)
                and set(mapping) == set(dict(criteria))
                and all(_nonblank(v) for v in mapping.values())
                and len(set(mapping.values())) == len(criteria)
            ):
                semantic = sorted((mapping[k], v) for k, v in criteria)
                canonical = list(definitions)
                canonical[i] = [qid, kind, instructions, semantic]
                family[qid] = digest(canonical)
    return ordinary, family


def structure_fingerprints(sample):
    occurrences = _occurrences(sample)
    state = _logical_state(sample, occurrences, [None] * len(occurrences))
    return _fingerprints(sample, state)[0]


def media_provenance(sample, prepared=None):
    occurrences = prepared.occurrences if prepared else _occurrences(sample)
    digests = prepared.digests if prepared else [None] * len(occurrences)
    return _media_provenance(occurrences, digests)


def _media_provenance(occurrences, digests):
    records = []
    for item, observed in zip(occurrences, digests):
        asset = item.asset
        digest = observed or asset.sha256
        records.append(
            {
                "kind": asset.kind,
                "reference": None
                if asset.reference.startswith("data:")
                else asset.reference,
                "sha256": digest.lower() if digest is not None else None,
                "num_frames": item.frames,
            }
        )
    return records


def prepare_sample(sample):
    """Read and verify each asset once for all live sides, before wire projection."""
    occurrences = _occurrences(sample)
    cache = {}
    urls, digests = [], []
    first_failure = None
    for occurrence in occurrences:
        key = id(occurrence.asset)
        if key not in cache:
            try:
                cache[key] = _read_media(occurrence.asset)
            except SampleFailure as failure:
                if first_failure is None:
                    first_failure = failure
                cache[key] = (None, None)
        url, digest = cache[key]
        urls.append(url)
        digests.append(digest)
    if first_failure is not None:
        first_failure.media_provenance = _media_provenance(occurrences, digests)
        raise first_failure
    state = _logical_state(sample, occurrences, digests)
    ordinary, family = _fingerprints(sample, state, families=True)
    structural = (
        _fingerprints(
            sample, _logical_state(sample, occurrences, [None] * len(occurrences))
        )[0]
        if occurrences
        else ordinary
    )
    return PreparedSample(
        sample.state, occurrences, urls, digests, ordinary, family, structural
    )


_PROTOCOLS = {
    "valen_qwen_v1": ("valen",),
    "valen_decision_v1": ("valen-decision",),
    "vjev_vision_v1": ("vjev", "v-jev"),
    "rsijev_xattn_v1": ("rsi-jev", "rsijev", "rsi-jev-vision"),
    "rsijev_text": ("rsi-jev-text",),
    "clef_joint_v1": ("clef",),
    "jevany_pointer_v1": ("jevany", "jevany-pointer"),
    "open_jev_choice": (
        "open-jev-pytorch",
        "open-jev",
    ),
    "openjev_branch_v03": (
        "openjev-pytorch",
        "openjev-branch",
    ),
    "tiny_jev_marker": (
        "tiny-jev-pytorch",
        "tiny-jev",
    ),
    "laya_markers_v1": ("laya", "laya-pytorch"),
    "kev_pointer_v1": (
        "kev-pytorch",
        "kev",
    ),
    "drex_pointer_v1": ("drex",),
    "decider_slot_v1": (
        "decider-pytorch",
        "decider",
    ),
    "task_json_v1": (),
    "thisthat_slot_v1": (
        "thisthat-pytorch",
        "this-that",
    ),
    "mica_labels_v1": ("mica",),
    "mica_gguf_v1": ("mica-llama-cpp-q5-b11010",),
    "jevk5_letters_v1": (
        "jevk5-pytorch",
        "jevk5",
    ),
    "jevk5_lite_v1": ("jevk5-lite-pytorch",),
    "jevk5_gguf_v1": ("jevk5-llama-cpp-q5-b11010",),
    "decider_gguf_v1": ("decider-llama-cpp-q4-0.3.35",),
    "decision_gguf_v1": ("decision-llama-cpp-0.3.35",),
    "bruv_direct_options_v1": ("bruv-pytorch",),
    "rsi_option_xattn_v1": ("rsi-pytorch",),
    "text-only": ("text_only",),
    "messages-image": (),
    "messages-video": (),
}


def recognized_protocol(value):
    if isinstance(value, str):
        value = value.strip().lower()
        for key, aliases in _PROTOCOLS.items():
            if value == key or value in aliases:
                return key
    return None


_MESSAGES_OBJECT_PROTOCOLS = ("valen_qwen_v1", "valen_decision_v1", "vjev_vision_v1")
_RSIJEV_PROTOCOLS = ("rsijev_xattn_v1", "rsijev_text")


def requires_text_projection(state, protocol):
    return (
        recognized_protocol(protocol) in _MESSAGES_OBJECT_PROTOCOLS
        and not isinstance(state, str)
        and _chat_messages(state) is None
    )


_QUESTION_LIMITS = {
    # Minimum/maximum choice count and maximum number of score levels.
    "valen_qwen_v1": (1, 255, 10),
    "valen_decision_v1": (1, 255, 255),
    "vjev_vision_v1": (2, 255, 10),
    "clef_joint_v1": (1, 255, 10),
    "jevany_pointer_v1": (1, 255, 255),
    "openjev_branch_v03": (2, 255, 10),
    "open_jev_choice": (1, 255, 10),
    "tiny_jev_marker": (1, 255, 10),
    "jevk5_letters_v1": (2, 16, 16),
}


def _check_question_limits(questions, protocol):
    if protocol not in _QUESTION_LIMITS and protocol not in _RSIJEV_PROTOCOLS:
        return
    if not 1 <= len(questions) <= 64:
        raise SampleFailure("unsupported_schema", "protocol requires 1 to 64 questions")
    if protocol in _RSIJEV_PROTOCOLS:
        # Both domain maxima depend on the loaded checkpoint.
        for question in questions.values():
            kind = question["type"]
            if kind in ("choice", "score") and len(question["criteria"]) < 2:
                raise SampleFailure(
                    "unsupported_schema", f"RSI-Jev {kind} requires at least 2 options"
                )
        return
    minimum, maximum, max_levels = _QUESTION_LIMITS[protocol]
    candidate_count = 0
    for question in questions.values():
        kind = question["type"]
        criteria = question.get("criteria")
        if kind == "noul":
            candidate_count += (
                1 if protocol in ("open_jev_choice", "vjev_vision_v1") else 2
            )
            if protocol in ("valen_qwen_v1", "vjev_vision_v1") and criteria is not None:
                raise SampleFailure(
                    "unsupported_schema", f"{protocol} uses fixed noul rubrics"
                )
            if (
                protocol == "valen_decision_v1"
                and criteria is not None
                and set(criteria) != {"true", "false"}
            ):
                raise SampleFailure(
                    "unsupported_schema", "Valen-Decision requires both noul rubrics"
                )
        else:
            candidate_count += len(criteria)
            if kind == "choice" and not minimum <= len(criteria) <= maximum:
                raise SampleFailure(
                    "unsupported_schema",
                    f"{protocol} requires {minimum} to {maximum} choices",
                )
            if kind == "score" and len(criteria) > max_levels:
                raise SampleFailure(
                    "unsupported_schema",
                    f"{protocol} accepts at most {max_levels} score levels",
                )
            if (
                protocol == "openjev_branch_v03"
                and kind == "choice"
                and len(set(criteria.values())) != len(criteria)
            ):
                raise SampleFailure(
                    "unsupported_schema",
                    "OpenJev branch needs distinct option descriptions",
                )
    total_limit = {
        "valen_qwen_v1": 256,
        "vjev_vision_v1": 256,
        "open_jev_choice": 256,
        "openjev_branch_v03": 256,
        "tiny_jev_marker": 256,
        "clef_joint_v1": 2048,
    }.get(protocol)
    if total_limit is not None and candidate_count > total_limit:
        raise SampleFailure(
            "unsupported_schema",
            f"{protocol} accepts at most {total_limit} candidates per request",
        )


def _check_compatibility(state, occurrences, wire, questions):
    fmt = wire.media_format
    protocol = recognized_protocol(wire.protocol)
    images = sum(item.asset.kind == "image" for item in occurrences)
    videos = len(occurrences) - images
    if fmt not in ("messages", "clef", "jevany"):
        raise ValueError("unsupported media format")
    if (
        occurrences
        and protocol in _RSIJEV_PROTOCOLS
        and isinstance(state, dict)
        and "messages" in state
        and len(state) > 1
    ):
        raise SampleFailure(
            "unsupported_schema",
            "RSI-Jev visual chat states cannot have sibling keys alongside messages",
        )
    if images and wire.supports_images is False:
        raise SampleFailure("unsupported_modality", "endpoint does not accept images")
    if videos and wire.supports_video is False:
        raise SampleFailure("unsupported_modality", "endpoint does not accept video")
    if fmt == "jevany" or protocol == "jevany_pointer_v1":
        if len(questions) != 1:
            raise SampleFailure(
                "unsupported_schema", "JevAny requires exactly one question"
            )
        if images > 2 or videos:
            raise SampleFailure(
                "unsupported_modality", "JevAny accepts at most two images and no video"
            )
    # Modality declarations alone do not identify a particular server/router.
    # Apply an explicitly chosen carrier's own schema and media limits, too.
    capability_only = protocol in (None, "messages-image", "messages-video")
    _check_question_limits(
        questions, recognized_protocol(fmt) if capability_only else protocol
    )
    if not images and not videos:
        return
    if fmt == "clef":
        if (
            not capability_only
            and protocol != "clef_joint_v1"
            or protocol == "messages-image"
            and videos
            or images > 8
            or videos > 1
        ):
            raise SampleFailure(
                "unsupported_modality", "endpoint or media count incompatible with Clef"
            )
    elif fmt == "jevany":
        if not capability_only and protocol != "jevany_pointer_v1":
            raise SampleFailure(
                "unsupported_modality", "endpoint does not accept JevAny media"
            )
    elif protocol == "valen_qwen_v1":
        if images > 8 or videos > 1 or images and videos:
            raise SampleFailure(
                "unsupported_modality", "Valen accepts up to eight images or one video"
            )
    elif protocol in ("valen_decision_v1", "vjev_vision_v1", "rsijev_xattn_v1"):
        if videos or images > (4 if protocol == "rsijev_xattn_v1" else 8):
            raise SampleFailure(
                "unsupported_modality", "image-only protocol or image count limit"
            )
    elif protocol == "messages-video" or protocol == "messages-image" and not videos:
        pass
    elif protocol is not None:
        raise SampleFailure(
            "unsupported_modality", "protocol cannot consume message media"
        )
    elif videos and not (wire.supports_video or wire.video_capable):
        raise SampleFailure(
            "unsupported_modality",
            "unidentified messages endpoint requires --video-capable",
        )


def _append_detached(state, content):
    messages = _chat_messages(state)
    if messages is not None:
        if messages and messages[-1].get("role") == "user":
            last = messages[-1]
            if isinstance(last.get("content"), str):
                last["content"] = [{"type": "text", "text": last["content"]}]
            if isinstance(last.get("content"), list):
                last["content"].extend(content)
                return state
        messages.append({"role": "user", "content": content})
        return state
    text = state if isinstance(state, str) else _json(state)
    return {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": text}, *content]}
        ]
    }


def preflight_systemone_request(sample, wire):
    """Validate this side's projected questions and media without reading assets."""
    validate_extra_body(wire.extra_body)
    questions = {key: validate_definition(q) for key, q in sample.questions.items()}
    if wire.strip_noul_criteria:
        for question in questions.values():
            if question["type"] == "noul" and "criteria" in question:
                rubrics = question.pop("criteria")
                for key in ("true", "false"):
                    if key in rubrics:
                        question["instructions"] += f"\n{key}: {rubrics[key]}"
    _check_compatibility(sample.state, _occurrences(sample), wire, questions)
    return questions


def serialize_systemone_request(sample, wire_options=None, prepared=None):
    wire = wire_options or WireOptions()
    questions = preflight_systemone_request(sample, wire)
    prepared = prepared if prepared is not None else prepare_sample(sample)
    return serialize_prepared_request(prepared, wire, questions)


def serialize_prepared_request(prepared, wire, questions):
    """Build one side's payload from its preflighted questions and shared media."""
    state = deepcopy(prepared.state)
    messages = _chat_messages(state)
    if (
        isinstance(state, list)
        and messages is not None
        and (
            wire.media_format == "messages"
            and prepared.occurrences
            or recognized_protocol(wire.protocol) in _MESSAGES_OBJECT_PROTOCOLS
        )
    ):
        state = {"messages": messages}
    carriers = {}
    detached = []
    counts = {"image": 0, "video": 0}
    for occurrence, url in zip(prepared.occurrences, prepared.urls):
        kind = occurrence.asset.kind
        counts[kind] += 1
        value = {"url": url}
        if kind == "video":
            value["num_frames"] = occurrence.frames
        if wire.media_format == "messages":
            if occurrence.position is not None:
                _set_url(messages, occurrence, url)
                continue
            key = kind + "_url"
            part = {"type": key, key: value}
        else:
            part = {"type": "text", "text": f"[{kind.title()} {counts[kind]}]"}
            if wire.media_format == "jevany":
                carriers.setdefault("media", []).append({"type": kind, "uri": url})
            elif kind == "image":
                carriers.setdefault("images", []).append(url)
            else:
                carriers.setdefault("videos", []).append(value)
        if occurrence.position is None:
            detached.append(part)
        else:
            i, j = occurrence.position
            messages[i]["content"][j] = part
    if detached:
        state = _append_detached(state, detached)
    elif requires_text_projection(state, wire.protocol):
        state = _json(state)
    return {"state": state, "questions": questions, **carriers, **wire.extra_body}
