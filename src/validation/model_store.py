"""Where trained models are kept: the models folder, or a GCS bucket (``model.store``).

A model too big to keep here - ugboost with thousands of trees - goes to the bucket
instead: a ugboost model is streamed straight up as PMML (no local copy), any other
is saved to a temporary file and uploaded. The models folder keeps a pointer in its
place, ``<variant><suffix>.gcs``, holding the object's gs:// uri; whatever reads a
model (inference, SHAP) downloads it for the moment it loads, then lets it go.

The transfer is the analyst's tool in the private environment's tools folder - the
module with ``upload_to_gcs(uri, model_or_file)`` and ``download_from_gcs(uri, path)``,
found there by those names unless ``model.store.module`` names it. It brings
gcs_data_manager (proxy, trust store, credentials) with it.

Objects in the bucket are never deleted from here: removing an evaluation removes
its pointers only.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

__all__ = ["POINTER", "save", "load", "fetched", "uri_for"]

POINTER = ".gcs"        # a model kept in the bucket: this file holds its uri


def _remote(store: Any) -> bool:
    return bool(store is not None and getattr(store, "uri", ""))


def _tool(store: Any) -> Any:
    """The transfer module, from the tools folder."""
    folder = getattr(store, "tools_path", None)
    if folder and folder not in sys.path:
        sys.path.insert(0, folder)
    name = getattr(store, "module", None) or _find(folder)
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"the model store's tool {name!r} is not importable - set "
                          "model.store.tools_path to the folder that holds it") from exc


def _find(folder: Optional[str]) -> str:
    """The module in ``folder`` that defines upload_to_gcs."""
    if not folder or not Path(folder).is_dir():
        raise ImportError("model.store.uri is set but not model.store.tools_path - the folder "
                          "with the upload_to_gcs tool")
    for path in sorted(Path(folder).glob("*.py")):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if "def upload_to_gcs" in text and "def download_from_gcs" in text:
            return path.stem
    raise ImportError(f"no module in {folder} defines upload_to_gcs and download_from_gcs - "
                      "name it in model.store.module")


def uri_for(store: Any, stem: Path, suffix: str) -> str:
    """The object a model at ``stem`` goes to: the store's prefix, then its path under
    the working folder (an evaluation's folder names it), then its suffix."""
    stem = Path(stem).resolve()
    try:
        rel = stem.relative_to(Path.cwd().resolve())
    except ValueError:
        rel = Path(*stem.parts[-4:])
    return f"{store.uri.rstrip('/')}/{rel.as_posix()}{suffix}"


def save(fam: Any, model: Any, stem: Path, store: Any = None) -> Path:
    """Keep a trained model: in the models folder, or - with a store - in the bucket,
    with a pointer in the folder. Returns the file the folder now holds."""
    if not _remote(store):
        return fam.save(model, stem)
    tool = _tool(store)
    uri = uri_for(store, stem, fam.suffix)
    if fam.suffix == ".pmml" and hasattr(model, "save_pmml"):
        tool.upload_to_gcs(uri, model)                 # streamed: no local copy
    else:
        with tempfile.TemporaryDirectory() as folder:
            tool.upload_to_gcs(uri, str(fam.save(model, Path(folder) / Path(stem).name)))
    pointer = Path(f"{stem}{fam.suffix}{POINTER}")
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(uri + "\n")
    return pointer


@contextmanager
def fetched(path: Path | str, store: Any = None) -> Iterator[Path]:
    """A model file to read: the file itself, or - a pointer - the model downloaded to
    a temporary file, gone when the block ends."""
    path = Path(path)
    if not path.name.endswith(POINTER):
        yield path
        return
    uri = path.read_text().strip()
    tool = _tool(store)
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / path.name[: -len(POINTER)]
        tool.download_from_gcs(uri, str(local))
        yield local


def load(fam: Any, path: Path | str, store: Any = None,
         params: Optional[Mapping[str, Any]] = None) -> Any:
    """A saved model, wherever it is kept."""
    with fetched(path, store) as local:
        return fam.load(local, params) if params is not None else fam.load(local)
