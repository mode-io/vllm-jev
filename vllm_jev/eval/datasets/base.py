"""Validated dataset records and revision-pinned, deferred media access."""

from __future__ import annotations

import fnmatch
import hashlib
import lzma
import re
import shutil
import stat
import tempfile
import threading
import zipfile
import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import contextmanager
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath

from ..schema import (
    EvalSample,
    MediaAsset,
    SampleFailure,
    message_media_parts,
    strict_json_loads,
    validate_definition,
    validate_target,
)


class DatasetError(ValueError):
    """An invalid selection, data file or unsafe dataset-supplied path."""


def require(condition, message):
    if not condition:
        raise DatasetError(message)


def nonblank(value, field):
    require(
        isinstance(value, str) and value.strip(), f"{field} must be a nonblank string"
    )
    return value


def object_field(value, field):
    require(isinstance(value, dict), f"{field} must be an object")
    return value


def fields(row, *names):
    missing = set(names).difference(row)
    require(not missing, f"missing fields {sorted(missing)}")


@contextmanager
def location(label):
    try:
        yield
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise DatasetError(f"{label}: {exc}") from exc


def safe_relative(name):
    """Interpret both POSIX and Windows syntax before consulting the host filesystem."""
    name = nonblank(name, "relative path")
    windows = PureWindowsPath(name)
    path = PurePosixPath(name.replace("\\", "/"))
    require(
        not (windows.anchor or path.is_absolute() or ".." in path.parts)
        and not any(
            ":" in part or "\x00" in part or part.endswith((" ", "."))
            for part in path.parts
        )
        and bool(path.parts)
        and not any(
            re.fullmatch(
                r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]",
                part.partition(".")[0].rstrip(),
                re.I,
            )
            for part in path.parts
        ),
        "unsafe relative path",
    )
    return path.as_posix()


def under_root(root, name):
    path = root / safe_relative(name)
    try:
        contained = path.resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError) as exc:
        raise DatasetError(f"cannot resolve dataset path: {name}") from exc
    require(contained, f"path escapes dataset root: {name}")
    return path


class Source:
    """Read metadata now, resolving a selected sample's assets only when needed."""

    def __init__(self, name, repo, local, revision, subsets, split, license_notes):
        self.root = None
        self.input_file = None
        self.files = set()
        self._downloads = {}
        self.position = name
        self.local_inputs = set()
        self.repo = repo
        self.revision = None
        self._archives = {}
        self._archive_lock = threading.Lock()
        self._temp = None
        if local is not None:
            supplied = Path(local).expanduser().resolve(strict=True)
            if supplied.is_file():
                require(name == "jsonl", "--dataset-dir must be a directory")
                self.input_file = supplied.name
                supplied = supplied.parent
            require(
                supplied.is_dir(), "--dataset-dir must be a directory or JSONL file"
            )
            self.root = supplied
        else:
            require(repo is not None, "local jsonl requires --dataset-dir")
            try:
                from huggingface_hub import HfApi

                info = HfApi().dataset_info(repo, revision=revision)
                self.revision = nonblank(info.sha, "Hub commit")
                self.files = {item.rfilename for item in info.siblings}
            except Exception as exc:
                raise DatasetError(
                    f"cannot resolve Hub dataset {repo} at {revision}"
                ) from exc
        self.metadata = {
            "name": name,
            "source": repo or "local JSONL",
            "revision": self.revision,
            "subsets": list(subsets),
            "split": split,
            "license_notes": license_notes,
            "source_files": [],
            "source_view": [],
            "rows_read": 0,
            "skipped_withheld": 0,
            "withheld": [],
        }

    def exists(self, name):
        name = safe_relative(name)
        if self.root is not None:
            return under_root(self.root, name).is_file()
        return name in self.files

    def glob(self, pattern):
        if self.root is not None:
            return sorted(
                p.relative_to(self.root).as_posix()
                for p in self.root.glob(pattern)
                if p.is_file()
            )
        return sorted(name for name in self.files if fnmatch.fnmatchcase(name, pattern))

    def file(self, name):
        name = safe_relative(name)
        if self.root is not None:
            path = under_root(self.root, name)
            if not path.is_file():
                raise FileNotFoundError(f"missing dataset file {name}")
            return path
        if name not in self.files:
            raise FileNotFoundError(f"missing dataset file {name} at {self.revision}")
        if name in self._downloads:
            return self._downloads[name]
        from huggingface_hub import hf_hub_download

        try:
            path = Path(
                hf_hub_download(
                    repo_id=self.repo,
                    repo_type="dataset",
                    revision=self.revision,
                    filename=name,
                )
            )
        except Exception as exc:
            raise OSError(f"cannot read {name} at {self.revision}") from exc
        self._downloads[name] = path
        return path

    def rows(self, name, *, columns=None):
        if self.root is not None:
            self.local_inputs.add(under_root(self.root, name))
        self.metadata["source_files"].append(name)
        view = Path(name).suffix.lstrip(".")
        if view not in self.metadata["source_view"]:
            self.metadata["source_view"].append(view)
        for number, row in read_rows(
            self.file(name), parquet=view == "parquet", columns=columns
        ):
            self.position = f"{name}:{number}"
            self.metadata["rows_read"] += 1
            yield number, row

    def media_source(self, reference, parent="", archive=None):
        """Validate record paths before selection, including missing assets."""
        name = safe_relative(str(PurePosixPath(parent) / safe_relative(reference)))
        if self.root is not None:
            self.local_inputs.add(under_root(self.root, name))
            if archive and self.exists(archive):
                self.local_inputs.add(under_root(self.root, archive))
        return partial(self._resolve_media, name, parent, archive)

    def _resolve_media(self, name, parent, archive):
        if self.exists(name):
            return self.file(name)
        if archive is None or not self.exists(archive):
            raise FileNotFoundError(f"missing media {name}")
        with self._archive_lock:
            if archive not in self._archives:
                if self._temp is None:
                    self._temp = tempfile.TemporaryDirectory(prefix="vllm-jev-eval-")
                cache = Path(self._temp.name) / str(len(self._archives))
                self._archives[archive] = AssetArchive(self.file(archive), cache)
            member = PurePosixPath(name).relative_to(parent).as_posix()
            return self._archives[archive].extract(member)


class AssetArchive:
    """Validate all paths before extracting any selected member into a private cache."""

    def __init__(self, path, cache):
        self.cache = cache
        try:
            self.archive = zipfile.ZipFile(path)
        except (OSError, EOFError, zipfile.BadZipFile) as exc:
            raise SampleFailure(
                "media_error", f"unreadable asset archive {path.name}"
            ) from exc
        self.entries = {}
        kinds = {}
        try:
            for info in self.archive.infolist():
                member = safe_relative(info.orig_filename)
                kind = stat.S_IFMT(info.external_attr >> 16)
                require(
                    kind in (0, stat.S_IFREG, stat.S_IFDIR),
                    "unsafe ZIP link or special member",
                )
                key = member.casefold()
                require(key not in kinds, "duplicate ZIP member")
                kinds[key] = info.is_dir()
                if not info.is_dir():
                    self.entries[member] = info
            for key in kinds:
                for parent in PurePosixPath(key).parents:
                    require(kinds.get(str(parent), True), "ZIP member under a file")
        except ValueError:
            self.archive.close()
            raise

    def extract(self, member):
        if member not in self.entries:
            raise FileNotFoundError(f"missing archived media {member}")
        info = self.entries[member]
        cache_name = hashlib.sha256(info.orig_filename.encode("utf-8")).hexdigest()
        target = under_root(self.cache, cache_name)
        if target.is_file():
            return target
        if info.file_size > 16 * 1024 * 1024:
            raise SampleFailure("invalid_media", "archived media exceeds 16 MiB")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache) as stage:
                temporary = Path(stage) / "member"
                with self.archive.open(info) as src, temporary.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                temporary.replace(target)
        except (
            OSError,
            EOFError,
            zlib.error,
            lzma.LZMAError,
            zipfile.BadZipFile,
            RuntimeError,
        ) as exc:
            raise SampleFailure(
                "media_error", f"unreadable archived media {member}"
            ) from exc
        return target


def open_parquet(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DatasetError(
            "Parquet requires pip install 'vllm-jev[eval]' or pip install pyarrow"
        ) from exc
    file = pq.ParquetFile(path)
    names = file.schema_arrow.names
    require(len(names) == len(set(names)), f"{path.name}: duplicate Parquet columns")
    return file


def read_rows(path, *, parquet=False, columns=None):
    if parquet:
        number = 0
        try:
            file = open_parquet(path)
            if columns:
                fields(file.schema_arrow.names, *columns)
            for batch in file.iter_batches(batch_size=64, columns=columns):
                for row in batch.to_pylist():
                    number += 1
                    yield number, row
        except (ValueError, OSError) as exc:
            raise DatasetError(f"{path.name}: invalid Parquet: {exc}") from exc
    else:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    with location(f"{path.name}:{number}"):
                        row = object_field(strict_json_loads(line), "row")
                    yield number, row


def document(value):
    return strict_json_loads(value) if isinstance(value, str) else value


def question_maps(definitions, targets, *, fallback=False):
    object_field(definitions, "questions")
    object_field(targets, "targets")
    require(
        bool(definitions) and definitions.keys() == targets.keys(),
        "question and target IDs must match exactly",
    )
    questions = {}
    gold = {}
    for qid, definition in definitions.items():
        with location(f"question {qid}"):
            nonblank(qid, "question ID")
            questions[qid] = validate_definition(
                definition, fallback_descriptions=fallback
            )
            gold[qid] = validate_target(questions[qid], targets[qid])
    return questions, gold


def media_assets(
    source, state, entries=(), *, parent="", archive=None, video_frames=None
):
    """Bind native message URLs in place or preserve ordered detached media."""
    require(isinstance(entries, (list, tuple)), "assets/media must be an ordered list")
    refs = [
        (path, kind, frames) for _, path, kind, frames in message_media_parts(state)
    ]

    manifest = {}
    for entry in entries:
        path = nonblank(object_field(entry, "asset")["path"], "asset path")
        if path in manifest:
            require(manifest[path] == entry, "conflicting manifest entries for media")
        manifest[path] = entry
    if refs:
        require(
            set(manifest) <= {r[0] for r in refs},
            "unreferenced entries in media manifest",
        )
    else:
        for entry in entries:
            path = entry["path"]
            kind = entry.get(
                "type", "video" if path.lower().endswith(".mp4") else "image"
            )
            refs.append((path, kind, entry.get("num_frames")))
    assets = []
    for path, kind, frames in refs:
        entry = manifest.get(path, {})
        require(kind in ("image", "video"), "unknown media modality")
        declared = entry.get("type")
        if declared in ("image", "video"):
            require(declared == kind, "conflicting media modality")
        digest = entry.get("sha256")
        if digest is not None:
            require(
                isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest),
                "invalid asset SHA-256",
            )
            digest = digest.lower()
        if kind == "video":
            if frames is None:
                frames = entry.get("num_frames")
            if frames is not None:
                require(
                    type(frames) is int and frames in range(2, 17, 2),
                    "invalid video frame count",
                )
            if video_frames is not None:
                frames = video_frames
        else:
            require(frames is None, "num_frames is only valid for video")
        src = (
            path
            if path.startswith("data:")
            else source.media_source(path, parent, archive)
        )
        assets.append(MediaAsset(kind, path, src, num_frames=frames, sha256=digest))
    return assets


class DatasetAdapter(ABC):
    """Selection is validated before any Hub lookup."""

    @abstractmethod
    def selection(self, subsets, split):
        """Return normalized subsets and split."""

    @abstractmethod
    def load(self, source: Source, subsets, split) -> Iterable[EvalSample]:
        """Yield complete shared states in source order."""


def select_subsets(requested, allowed, default, *, expand_all=False):
    values = list(requested) if requested else list(default)
    require(len(values) == len(set(values)), "duplicate subset selection")
    if "all" in values:
        require(len(values) == 1, "all cannot be combined with component subsets")
        if expand_all:
            return sorted(allowed)
    require(
        set(values) <= set(allowed), f"unknown subset; choose from {', '.join(allowed)}"
    )
    return sorted(values)


def select_split(value, allowed, default):
    value = default if value is None else value
    require(value in allowed, f"invalid split; expected one of {allowed}")
    return value


def native_fields(row):
    fields(row, "request", "targets", "assets", "group_id", "meta")
    require(
        not ({"state", "questions"} & row.keys()), "mixed native and canonical envelope"
    )
    request = object_field(row["request"], "request")
    fields(request, "state", "questions")
    require(request["state"] is not None, "missing state")
    object_field(request["questions"], "questions")
    object_field(row["targets"], "targets")
    object_field(row["meta"], "meta")
    return request["state"], request["questions"], row["meta"]


def projected_targets(row, origins):
    """Native Valen targets contain a probabilities field per question."""
    return {
        qid: {
            "probabilities": object_field(value, f"target {qid}")["probabilities"],
            "target_origin": origins[qid],
            "exclude_from_hard_accuracy": origins[qid] == "human_soft",
        }
        for qid, value in row["targets"].items()
    }
