"""The two modes a use case runs in: what they share, and where they differ.

Shared by both - nothing below branches on the mode: the ideation (ideas from the
engines and lenses, a written direction, the wiki), the agent's tools,
linkage and aggregates, the code guards and complexity cap, the feature pool, and
the Comparison analysis.

Where they differ - every difference is a field here, read where it applies:

                 model (default)                        no model (``data.no_model``)
    rows         a screen sample of the model data      the target cases' rows file
                 (discovery.screen_paths)               (target_cases.rows)
    sources      the additional data folder             the target cases' folder: each
                 (discovery.additional_data.dir)        table beside its sample JSON - and
                                                        the scope's variable lists there
    verified     screened: its gains over base clear    its script runs and gives the
                 the run's screening metrics            cases values - nothing screened
    auto-        what the subdomain's reviewed cases    a reviewed case of the subdomain
    discovery    teach together and their patterns;     at random, a pattern of it each
                 with few, the made themes too          round (agent.themes)
    analyses     comparison, metrics, segmentation,     comparison (agent.analyses)
                 inference
    Setup        every block                            the task, the cases, and the scope
                                                        data requests draw on

The code that differs: ``Workspace.from_config`` builds the rows
(``_from_model_data`` / ``_from_cases``), ``Workspace.extra_dir`` finds the sources,
``agent.tools.screen`` verifies (``_screen`` / ``_ran``), ``agent.composer.sections``
words the brief from the mode's texts, and the app reads the same mode from the
workspace (``web/src/mode.ts``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["Mode", "MODEL", "NO_MODEL", "mode_of"]


@dataclass(frozen=True)
class Mode:
    name: str                   # "model" | "no_model"
    screened: bool              # a feature is verified by the screen's fit, else by running
    rows: str                   # what the rows features run on are, in words
    levels: dict[str, str]      # what each feature level reads, in words
    verifies: str               # what makes a feature verified, in words

    def describe(self) -> dict[str, Any]:
        """The mode as the app reads it."""
        return asdict(self)


MODEL = Mode(
    name="model", screened=True,
    rows="a screen sample of the model data",
    levels={"L1": "the model dataset", "L2": "additional data", "L3": "data requests"},
    verifies="its gains over base clear the run's screening metrics")

NO_MODEL = Mode(
    name="no_model", screened=False,
    rows="the target cases' rows",
    levels={"L1": "the cases' rows", "L2": "the cases' tables", "L3": "data requests"},
    verifies="its script runs on the cases and gives them values - nothing is screened")


def mode_of(cfg: Any) -> Mode:
    """The mode a config runs in."""
    return NO_MODEL if getattr(cfg.data, "no_model", False) else MODEL
