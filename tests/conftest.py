import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))   # for `from synthetic import make_frame`

import pytest


@pytest.fixture(autouse=True, scope="session")
def _not_the_real_wiki(tmp_path_factory):
    """Every test's wiki is a wiki of its own - never the developer's ``wiki/``, which
    may hold a private use case's material (and is ingested with whatever model a
    test's config names)."""
    from agent import wiki

    real, wiki.WIKI_DIR = wiki.WIKI_DIR, tmp_path_factory.mktemp("wiki")
    yield
    wiki.WIKI_DIR = real
