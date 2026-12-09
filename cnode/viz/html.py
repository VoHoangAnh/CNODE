"""Self-contained interactive HTML viewer for CNODE forecasts on a 3D cortical surface.

The page shows both hemispheres coloured by forecast cortical thickness, its change from
baseline (mm or %), or the absolute forecast error at the held-out scan. A time slider
scrubs the continuous ODE trajectory (including extrapolation beyond the last scan), and an
optional "simulated atrophy" mode displaces the pial surface along its normals by the
predicted thickness change (exaggerated by a user-chosen factor, since real yearly changes
are ~0.01-0.05 mm and invisible at true scale).

Mesh geometry is embedded as base64 typed arrays, regional values as JSON, so a single
file opens offline in any browser (with ``inline_js=True``) and can be shared as is.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .surface import HEMIS, BrainMesh

_TEMPLATE = Path(__file__).parent / "templates" / "viewer.html"
PLOTLY_CDN = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def mesh_payload(mesh: BrainMesh, surfaces: Optional[Sequence[str]] = None) -> Dict:
    """Encode geometry, faces, labels and sulcal depth as base64 typed arrays."""
    surfaces = [s for s in (surfaces or ("inflated", "pial")) if s in mesh.surface_names]
    if not surfaces:
        surfaces = mesh.surface_names[:1]
    out = {"name": mesh.name, "surfaces": surfaces}
    for hemi in HEMIS:
        h = mesh[hemi]
        faces = h.faces.astype(np.uint16 if h.n_vertices < 65536 else np.uint32)
        out[hemi] = {
            "nv": h.n_vertices,
            "coords": {s: _b64(np.round(h.surfaces[s], 2).astype(np.float32)) for s in surfaces},
            "faces": _b64(faces), "faces_dtype": str(faces.dtype),
            "labels": _b64(h.labels.astype(np.int16)),
            "sulc": _b64(h.sulc.astype(np.float32)) if h.sulc is not None else None,
        }
    return out


def entries_from_forecasts(fc: Dict, max_subjects: Optional[int] = None) -> list:
    """Turn ``export_forecasts`` output into viewer entries (cohort views first)."""
    entries = []
    ce = fc.get("cohort_elapsed")
    if ce and ce["traj"]:
        entries.append({"label": f"Cohort mean (n={ce['n']}), years since baseline", "kind": "cohort",
                        "axis": "elapsed", "grid": ce["grid"], "traj": ce["traj"], "n": ce["n"],
                        "err": np.mean([s["target_abs_error"] for s in fc["subjects"]], 0).round(4).tolist()})
    ca = fc.get("cohort_aligned")
    if ca and len(ca["grid"]) >= 2:
        entries.append({"label": "Cohort on the aligned disease timeline t̃", "kind": "cohort",
                        "axis": "aligned", "grid": ca["grid"], "traj": ca["traj"], "n": len(fc["subjects"])})
    subjects = fc["subjects"][:max_subjects] if max_subjects else fc["subjects"]
    for s in subjects:
        entries.append({"label": f"Subject {s['id']}", "kind": "subject", "axis": "elapsed",
                        "grid": fc["grid"], "traj": s["traj"], "aligned_grid": s["aligned_grid"],
                        "obs_times": s["obs_times"], "obs": s["obs"], "is_target": s["is_target"],
                        "err": s["target_abs_error"], "tau": s["tau"], "gamma": s["gamma"],
                        "age": s["age"], "sex": s["sex"]})
    return entries


def render_viewer(forecasts: Dict, mesh: BrainMesh, out_html: str | Path,
                  title: str = "CNODE cortical forecast", note: str = "",
                  surfaces: Optional[Sequence[str]] = None, inline_js: bool = False,
                  max_subjects: Optional[int] = None, standalone: bool = True) -> Path:
    """Write the interactive viewer to ``out_html`` and return its path.

    ``standalone=False`` omits the <!doctype>/<head> skeleton (for hosts that add their own).
    """
    D = len(forecasts["region_names"])
    nv = mesh.lh.n_vertices + mesh.rh.n_vertices
    if D == 68:
        mapping = "region"
    elif D == nv:
        mapping = "vertex"   # vertex-wise features on the same template mesh
    else:
        raise ValueError(f"{D} features match neither 68 DK regions nor the mesh's {nv} vertices")

    entries = entries_from_forecasts(forecasts, max_subjects)
    # Pre-select the region that thins most in the cohort mean, so the chart opens populated.
    t0, t1 = np.asarray(entries[0]["traj"][0]), np.asarray(entries[0]["traj"][-1])
    payload = {"title": title, "note": note, "units": forecasts.get("units", "mm"),
               "model": forecasts.get("model"), "region_names": forecasts["region_names"],
               "mapping": mapping, "mesh": mesh_payload(mesh, surfaces), "entries": entries,
               "default_region": int(np.argmin(t1 - t0))}

    if inline_js:
        try:
            import plotly
        except ImportError as exc:
            raise ImportError("--inline-js needs the `plotly` Python package (for its plotly.min.js)") from exc
        js_path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        plotly_tag = "<script>" + js_path.read_text(encoding="utf-8") + "</script>"
    else:
        plotly_tag = f'<script src="{PLOTLY_CDN}"></script>'

    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = (_TEMPLATE.read_text(encoding="utf-8")
            .replace("__TITLE__", _escape(title))
            .replace("__PAYLOAD__", data)
            .replace("__PLOTLY__", plotly_tag))
    if standalone:
        html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                '</head>\n<body>\n' + html + '\n</body>\n</html>\n')
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;").replace("'", "&#39;"))
