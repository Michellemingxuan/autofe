"""The analyses an evaluation is made of - which a use case runs is its choice.

Each analysis is a page under Evaluate, registered here by name:

    comparison   cases against non-cases on pool features      needs: cases
    metrics      performance on test / OOT                     needs: an evaluation
    segments     performance per segment of test / OOT         needs: an evaluation
    inference    how much earlier the new model reacts on the  needs: an evaluation
                 target cases                                  and the cases

A use case picks its analyses in its config (``analyses: [comparison, metrics]``);
unset, the ones its task fits (``tasks``). In a no-model use case
(``data.no_model``) only those that need no model are offered.

To add one: register it below, write its backend (a module under ``agent``, an
endpoint in ``agent.server``) and its page (a component in ``web/src/components``,
named in ``web/src/analyses.tsx``). Nothing else lists them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

__all__ = ["Analysis", "ANALYSES", "available", "enabled", "describe"]


@dataclass(frozen=True)
class Analysis:
    name: str
    label: str                   # its page's name in the Evaluate menu
    page: str                    # its route in the app
    needs: str                   # "cases" (no model) | "evaluation" (a trained model)
    help: str = ""
    tasks: Optional[tuple[str, ...]] = None     # the tasks it fits; None: every one
    default: bool = True         # on unless the config chooses otherwise
    extra: dict[str, Any] = field(default_factory=dict)


ANALYSES: dict[str, Analysis] = {a.name: a for a in [
    Analysis("comparison", "Comparison", "comparison", "cases",
             "Pool features on the target cases against as many non-cases: how they differ, "
             "and whether they react as a case's event nears - no model needed"),
    Analysis("metrics", "Metrics results", "results", "evaluation",
             "Each evaluated feature's gain over base on test / OOT, on the use case's metrics"),
    Analysis("segments", "Segmentation results", "segments", "evaluation",
             "Evaluated features' gains within segments of test / OOT, cut by a column's values"),
    Analysis("inference", "Inference results", "inference", "evaluation",
             "The target cases scored by base and by each evaluated model: how much earlier "
             "the new one flags them", tasks=("binary",)),
]}


def available(cfg: Any) -> list[Analysis]:
    """The analyses a use case may run: those its task fits - and with no model,
    those that need none."""
    from agent.modes import NO_MODEL, mode_of

    cases_only = mode_of(cfg) is NO_MODEL
    return [a for a in ANALYSES.values()
            if (a.tasks is None or cfg.model.task in a.tasks)
            and not (cases_only and a.needs != "cases")]


def enabled(cfg: Any) -> list[Analysis]:
    """The analyses a use case runs, in the registry's order: its choice
    (``analyses``), else every available one on by default."""
    offered = available(cfg)
    chosen = getattr(cfg, "analyses", None)
    if chosen is None:
        return [a for a in offered if a.default]
    return [a for a in offered if a.name in chosen]


def describe(cfg: Any) -> list[dict[str, Any]]:
    """The enabled analyses, as the app lists them."""
    return [{k: v for k, v in asdict(a).items() if k != "extra"} for a in enabled(cfg)]
