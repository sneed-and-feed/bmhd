"""Packaging, typing, numerical edge cases, Studio HTML quality, and schema hygiene tests for `bmhd`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

import bmhd

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_py_typed_marker_and_public_exports() -> None:
    pkg_dir = Path(bmhd.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), "PEP 561 py.typed marker is missing"
    assert bmhd.__all__, "__all__ must be non-empty"
    for sym in bmhd.__all__:
        assert hasattr(bmhd, sym), f"Missing exported symbol in bmhd.__all__: {sym}"


def test_numerical_edge_case_finiteness_guards() -> None:
    eng = bmhd.IssanNonSymmetricEquilibriumEngine(family=1, tau0=0.38)
    with pytest.raises(ValueError, match="finite"):
        eng.compute_cartesian(np.array([np.nan]), np.array([0.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="finite"):
        eng.compute_cartesian(np.array([0.0]), np.array([np.inf]), np.array([0.0]))

    empty = np.zeros((0,), dtype=np.float64)
    res = eng.compute_cartesian(empty, empty, empty)
    assert res["psi"].shape == (0,)


def test_portable_studio_html_quality_and_zero_cdn() -> None:
    html_path = REPO_ROOT / "studio" / "bmhd_portable_studio.html"
    assert html_path.is_file()
    html = html_path.read_text(encoding="utf-8")

    assert "devicePixelRatio" in html, "Studio must implement High-DPI devicePixelRatio scaling"
    assert "@media" in html, "Studio must include responsive @media CSS rules"
    assert "pointerdown" in html, "Studio must bind Pointer Events for touch/mouse controls"
    assert "keydown" in html, "Studio must include keyboard navigation shortcuts"
    assert not re.search(r"https?://(?:cdn|unpkg|cdnjs|fonts\.googleapis)", html), "External CDN forbidden"
    assert "webgl" not in html.lower(), "Studio is HTML5 2D Canvas and must not claim WebGL"


def test_results_json_schema_and_zero_leaks() -> None:
    leak_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/home/sneed|stealth)", re.IGNORECASE)
    for json_path in sorted((REPO_ROOT / "results").glob("*.json")):
        raw = json_path.read_text(encoding="utf-8")
        assert not leak_re.search(raw), f"Found forbidden path/prose leak in {json_path.name}"
        data = json.loads(raw)
        assert isinstance(data, dict) and data

    for rel in ("README.md", "docs/ARCHITECTURE.md", "bmhd/stylo_diagnostic_bridge.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not leak_re.search(text), f"Leak found in {rel}"
        assert "webgl" not in text.lower(), f"False WebGL claim in {rel}"
