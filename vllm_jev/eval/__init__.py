"""Public extension interfaces for System One evaluation."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "AccuracyEvalRunner": "runner",
    "DatasetAdapter": "datasets.base",
    "DatasetRegistry": "datasets",
    "EvalRunner": "runner",
    "EvalSample": "schema",
    "EvalTransport": "transport",
    "HttpSystemOneTransport": "transport",
    "WireOptions": "schema",
    "compute_eval_report": "report",
    "load_dataset_samples": "datasets",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module("." + _EXPORTS[name], __name__), name)
