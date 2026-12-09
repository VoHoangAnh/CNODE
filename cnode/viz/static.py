"""Publication-style static brain figures (PNG/PDF/SVG) with matplotlib only.

A small software renderer: each view rotates the mesh, applies Lambert shading, sorts
triangles back-to-front and draws them as a 2D ``PolyCollection``. This avoids a VTK /
PyVista / nilearn-plotting dependency and gives identical results on headless servers.

``forecast_figure`` lays out one row per time point and four views per row
(left lateral, left medial, right medial, right lateral), the usual grid for cortical maps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .surface import BrainMesh

# (azimuth around z, elevation) in degrees; camera looks along -view direction.
VIEWS = {"lateral_lh": (180, 0), "medial_lh": (0, 0), "medial_rh": (180, 0), "lateral_rh": (0, 0),
         "dorsal": (0, 90), "ventral": (0, -90), "anterior": (90, 0), "posterior": (-90, 0)}


def _rotation(azim: float, elev: float) -> np.ndarray:
    """Rotation mapping world coordinates to (screen x, screen y, depth towards camera)."""
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # towards camera
    up = np.array([0.0, 0.0, 1.0]) if abs(elev) < 80 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    return np.stack([right, up, view])


def draw_surface(ax, coords: np.ndarray, faces: np.ndarray, vertex_rgb: np.ndarray,
                 view: str = "lateral_lh", ambient: float = 0.45) -> None:
    """Draw one shaded mesh into a matplotlib axis."""
    from matplotlib.collections import PolyCollection

    R = _rotation(*VIEWS[view])
    p = (coords - coords.mean(0)) @ R.T
    tri = p[faces]                                            # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # Orient normals outward (FreeSurfer winding is consistent but its sign varies by tool).
    if np.mean(np.sum(n * tri.mean(1), 1)) < 0:
        n = -n
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = ambient + (1 - ambient) * np.clip(n @ light, 0, 1)
    visible = n[:, 2] > -0.05                                 # cheap back-face culling
    order = np.argsort(tri[:, :, 2].mean(1))                  # painter's algorithm
    order = order[visible[order]]
    rgb = vertex_rgb[faces].mean(1) * shade[:, None]
    pc = PolyCollection(tri[order, :, :2], facecolors=np.clip(rgb[order], 0, 1),
                        edgecolors="none", antialiased=False)
    ax.add_collection(pc)
    ax.set_xlim(p[:, 0].min(), p[:, 0].max())
    ax.set_ylim(p[:, 1].min(), p[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")


def forecast_figure(forecasts: Dict, mesh: BrainMesh, out: str | Path, subject: Optional[str] = None,
                    years: Sequence[float] = (1.0, 2.0, 3.0), measure: str = "change",
                    surface: str = "inflated", vlim: Optional[float] = None, dpi: int = 200) -> Path:
    """Grid figure: rows = forecast horizons, columns = 4 standard views.

    measure: "change" (mm vs. baseline), "percent" (% vs. baseline) or "thickness" (mm).
    subject: a subject id from the forecasts, or None for the cohort mean.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    if subject is None:
        traj, label = np.asarray(forecasts["cohort_elapsed"]["traj"]), "cohort mean"
    else:
        match = [s for s in forecasts["subjects"] if s["id"] == subject]
        if not match:
            raise KeyError(f"Subject {subject} not in forecasts")
        traj, label = np.asarray(match[0]["traj"]), f"subject {subject}"
    grid = np.asarray(forecasts["grid"])
    rows = [int(np.argmin(np.abs(grid - y))) for y in years]

    if measure == "thickness":
        vals = traj[rows]
        lo, hi = np.percentile(traj, [2, 98])
        cmap, norm, unit = matplotlib.colormaps["magma"], colors.Normalize(lo, hi), "thickness (mm)"
    else:
        vals = traj[rows] - traj[0]
        unit = "change from baseline (mm)"
        if measure == "percent":
            vals, unit = 100 * vals / traj[0], "change from baseline (%)"
        a = vlim or float(np.percentile(np.abs(vals), 98)) or 1.0
        cmap, norm = matplotlib.colormaps["RdBu"], colors.TwoSlopeNorm(0, -a, a)

    surf = surface if surface in mesh.surface_names else mesh.surface_names[0]
    views = [("lh", "lateral_lh"), ("lh", "medial_lh"), ("rh", "medial_rh"), ("rh", "lateral_rh")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.2 * len(rows) + 0.6), squeeze=False)
    for r, (ti, v68) in enumerate(zip(rows, vals)):
        for c, (hemi, view) in enumerate(views):
            h = mesh[hemi]
            v = mesh.region_to_vertex(v68, hemi)
            rgb = cmap(norm(np.nan_to_num(v)))[:, :3]
            sh = h.sulc if h.sulc is not None else np.zeros(h.n_vertices)
            sh = (sh - sh.min()) / (np.ptp(sh) + 1e-9)
            rgb[np.isnan(v)] = (0.62 - 0.2 * sh[np.isnan(v)])[:, None]      # medial wall in grey
            rgb *= (1 - 0.18 * sh)[:, None]                                 # fold shading
            draw_surface(axes[r, c], h.surfaces[surf], h.faces, rgb, view)
        axes[r, 0].text(-0.05, 0.5, f"+{grid[ti]:.1f} y", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=11)
    for c, t in enumerate(["Left lateral", "Left medial", "Right medial", "Right lateral"]):
        axes[0, c].set_title(t, fontsize=10)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.3, 0.07, 0.4, 0.018])
    fig.colorbar(sm, cax=cax, orientation="horizontal").set_label(f"{unit}, {label}", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.15, wspace=0.02, hspace=0.05)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
