import json
import re

import numpy as np
import pytest

from cnode.viz.forecast import export_forecasts
from cnode.viz.html import render_viewer
from cnode.viz.surface import BrainMesh, Hemisphere, load_fsaverage5_labels, vertex_normals
from cnode.train import run_cv


def _toy_mesh() -> BrainMesh:
    """Two small icosahedron-like hemispheres with every DK region represented."""
    rng = np.random.default_rng(0)
    hemis = []
    for h in range(2):
        pts = rng.standard_normal((80, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        pts *= 40
        pts[:, 0] += (-1) ** (h + 1) * 45
        from scipy.spatial import ConvexHull
        faces = ConvexHull(pts).simplices
        # ConvexHull winding is arbitrary; orient every face outward like a FreeSurfer mesh.
        tri = pts[faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = np.sum(fn * (tri.mean(1) - pts.mean(0)), 1) < 0
        faces[flip] = faces[flip][:, ::-1]
        labels = np.r_[np.arange(34), np.arange(34), -np.ones(12, int)].astype(np.int16) + 34 * h
        labels[labels < 34 * h] = -1
        hemis.append(Hemisphere({"pial": pts.astype(np.float32)}, faces, labels, rng.standard_normal(80)))
    return BrainMesh(hemis[0], hemis[1], "toy")


def test_shipped_labels_cover_all_68_regions():
    lab = load_fsaverage5_labels()
    assert lab["lh"].size == lab["rh"].size == 10242
    assert set(np.unique(lab["lh"])) == set(range(34)) | {-1}
    assert set(np.unique(lab["rh"])) == set(range(34, 68)) | {-1}


def test_region_to_vertex_and_normals():
    mesh = _toy_mesh()
    vals = np.arange(68, dtype=np.float32)
    v = mesh.region_to_vertex(vals, "rh")
    lab = mesh.rh.labels
    assert np.all(v[lab >= 0] == lab[lab >= 0]) and np.all(np.isnan(v[lab < 0]))
    n = vertex_normals(mesh.lh.surfaces["pial"], mesh.lh.faces)
    c = mesh.lh.surfaces["pial"] - mesh.lh.surfaces["pial"].mean(0)
    assert np.mean(np.sum(n * c, 1) > 0) > 0.95          # outward on a sphere


@pytest.fixture
def forecasts(synthetic_dir, tiny_cfg, tmp_path):
    cfg = {**tiny_cfg, "eval": {**tiny_cfg["eval"], "save_checkpoints": True}}
    run_cv(str(synthetic_dir), str(tmp_path / "run"), ["cnode"], cfg)
    return export_forecasts(tmp_path / "run" / "checkpoints" / "cnode_fold0.pt", synthetic_dir,
                            extra_years=1.0, n_points=11)


def test_export_forecasts(forecasts):
    assert forecasts["units"] == "mm" and len(forecasts["region_names"]) == 68
    s = forecasts["subjects"][0]
    assert np.asarray(s["traj"]).shape == (11, 68)
    assert s["is_target"][-1] and not any(s["is_target"][:-1])
    assert forecasts["grid"][-1] == pytest.approx(max(x["obs_times"][-1] for x in forecasts["subjects"]) + 1.0, abs=1e-3)
    # Values are back in millimetres (synthetic thickness ~2-3.3 mm), not z-scores.
    assert 1.0 < np.mean(s["traj"]) < 4.0
    # Aligned times follow Eq. 2: t~ = tau + gamma * t.
    np.testing.assert_allclose(s["aligned_grid"], s["tau"] + s["gamma"] * np.asarray(forecasts["grid"]), atol=1e-3)


def test_render_viewer_roundtrip(forecasts, tmp_path):
    pytest.importorskip("scipy")
    out = render_viewer(forecasts, _toy_mesh(), tmp_path / "v.html", title="T <x>")
    html = out.read_text()
    assert html.startswith("<!doctype html>") and "T &lt;x&gt;" in html
    payload = json.loads(re.search(r'id="payload">(.*?)</script>', html, re.S).group(1))
    assert payload["mapping"] == "region" and payload["mesh"]["lh"]["nv"] == 80
    kinds = [e["kind"] for e in payload["entries"]]
    assert kinds[0] == "cohort" and kinds.count("subject") == len(forecasts["subjects"])


def test_static_figure(forecasts, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    from cnode.viz.static import forecast_figure
    out = forecast_figure(forecasts, _toy_mesh(), tmp_path / "f.png", years=(0.5, 1.0), surface="pial", dpi=50)
    assert out.exists() and out.stat().st_size > 1000
