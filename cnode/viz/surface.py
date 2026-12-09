"""Cortical surface meshes with Desikan-Killiany labels, for projecting CNODE forecasts.

Two sources are supported:

* ``load_fsaverage5()`` -- the fsaverage5 template (10242 vertices per hemisphere). Meshes
  come from nilearn (bundled offline) or from ``$FREESURFER_HOME/subjects/fsaverage5``;
  vertex labels come from the shipped ``assets/aparc_fsa5_dk68.npz`` (see assets/NOTICE).
* ``load_freesurfer_subject(dir)`` -- any FreeSurfer subject, e.g. a PPMI participant's own
  reconstruction, so predicted thickness can be shown on the patient's native anatomy.
  Labels are read from ``label/?h.aparc.annot``.

Every mesh carries ``labels``: the CNODE feature index (0..67) of each vertex, or -1 for
vertices outside the 68 DK regions (medial wall, corpus callosum, "unknown").
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..data.freesurfer import DK_REGIONS

_ASSETS = Path(__file__).parent / "assets"
HEMIS = ("lh", "rh")


@dataclass
class Hemisphere:
    """One hemisphere: several surfaces sharing the same faces and vertex labels."""

    surfaces: Dict[str, np.ndarray]           # name -> (V, 3) float32 coordinates (mm)
    faces: np.ndarray                         # (F, 3) int
    labels: np.ndarray                        # (V,) int, CNODE feature index or -1
    sulc: Optional[np.ndarray] = None         # (V,) sulcal depth, used for shading

    @property
    def n_vertices(self) -> int:
        return int(self.labels.shape[0])


@dataclass
class BrainMesh:
    lh: Hemisphere
    rh: Hemisphere
    name: str = "fsaverage5"
    meta: Dict = field(default_factory=dict)

    def __getitem__(self, hemi: str) -> Hemisphere:
        return {"lh": self.lh, "rh": self.rh}[hemi]

    @property
    def surface_names(self):
        return [s for s in self.lh.surfaces if s in self.rh.surfaces]

    def region_to_vertex(self, values: np.ndarray, hemi: str, fill: float = np.nan) -> np.ndarray:
        """Map a (..., 68) array of regional values to (..., V) vertex values of ``hemi``."""
        values = np.asarray(values, dtype=np.float32)
        lab = self[hemi].labels
        out = np.full(values.shape[:-1] + (lab.size,), fill, np.float32)
        ok = lab >= 0
        out[..., ok] = values[..., lab[ok]]
        return out


# ---------------------------------------------------------------------------
# fsaverage5 template
# ---------------------------------------------------------------------------
def load_fsaverage5_labels() -> Dict[str, np.ndarray]:
    with np.load(_ASSETS / "aparc_fsa5_dk68.npz") as z:
        return {"lh": z["lh"].astype(np.int16), "rh": z["rh"].astype(np.int16)}


def _fsaverage5_from_nilearn():
    from nilearn import datasets  # optional dependency

    fs = datasets.load_fsaverage("fsaverage5")
    out = {}
    for hemi, part in (("lh", "left"), ("rh", "right")):
        surfaces = {name: np.asarray(fs[name].parts[part].coordinates, np.float32)
                    for name in ("pial", "inflated", "white_matter") if name in fs}
        if "white_matter" in surfaces:
            surfaces["white"] = surfaces.pop("white_matter")
        faces = np.asarray(fs["pial"].parts[part].faces, np.int64)
        out[hemi] = (surfaces, faces)
    try:
        sulc = datasets.load_fsaverage_data(mesh="fsaverage5", data_type="sulcal")
        sulc = {"lh": np.asarray(sulc.data.parts["left"]), "rh": np.asarray(sulc.data.parts["right"])}
    except Exception:  # pragma: no cover - older nilearn
        sulc = {"lh": None, "rh": None}
    return out, sulc


def load_fsaverage5(freesurfer_home: Optional[str] = None) -> BrainMesh:
    """fsaverage5 with pial / inflated / white surfaces and DK labels.

    Uses nilearn when installed; otherwise reads ``$FREESURFER_HOME/subjects/fsaverage5``.
    """
    labels = load_fsaverage5_labels()
    try:
        meshes, sulc = _fsaverage5_from_nilearn()
        source = "nilearn"
    except ImportError:
        home = freesurfer_home or os.environ.get("FREESURFER_HOME")
        if not home:
            raise ImportError("fsaverage5 needs either `pip install nilearn` or a FreeSurfer "
                              "installation (set FREESURFER_HOME).")
        sub = load_freesurfer_subject(Path(home) / "subjects" / "fsaverage5", name="fsaverage5")
        for hemi in HEMIS:  # keep the shipped labels for consistency across sources
            sub[hemi].labels = labels[hemi]
        sub.meta["source"] = "freesurfer"
        return sub

    hemis = {}
    for hemi in HEMIS:
        surfaces, faces = meshes[hemi]
        if surfaces["pial"].shape[0] != labels[hemi].size:
            raise ValueError("fsaverage5 mesh and label file disagree on the vertex count")
        hemis[hemi] = Hemisphere(surfaces, faces, labels[hemi], sulc[hemi])
    return BrainMesh(hemis["lh"], hemis["rh"], "fsaverage5", {"source": source})


# ---------------------------------------------------------------------------
# Native FreeSurfer subject
# ---------------------------------------------------------------------------
def load_freesurfer_subject(subject_dir: str | Path, surfaces=("pial", "inflated", "white"),
                            annot: str = "aparc", name: Optional[str] = None) -> BrainMesh:
    """Load a FreeSurfer subject's surfaces and DK annotation (requires nibabel).

    Native meshes have ~130k vertices per hemisphere; the interactive viewer works but
    the HTML file becomes large (tens of MB).
    """
    from nibabel.freesurfer import read_annot, read_geometry, read_morph_data

    subject_dir = Path(subject_dir)
    region_index = {r: i for i, r in enumerate(DK_REGIONS)}
    hemis = {}
    for h_i, hemi in enumerate(HEMIS):
        surfs, faces = {}, None
        for s in surfaces:
            f = subject_dir / "surf" / f"{hemi}.{s}"
            if f.exists():
                coords, fcs = read_geometry(str(f))
                surfs[s] = coords.astype(np.float32)
                faces = fcs if faces is None else faces
        if "pial" not in surfs:
            raise FileNotFoundError(f"{subject_dir}/surf/{hemi}.pial not found")
        annot_labels, _, names = read_annot(str(subject_dir / "label" / f"{hemi}.{annot}.annot"))
        names = [n.decode() if isinstance(n, bytes) else n for n in names]
        lut = np.array([region_index.get(n, -1) for n in names], np.int16)
        lab = np.where(annot_labels >= 0, lut[np.clip(annot_labels, 0, None)], -1)
        lab = np.where(lab >= 0, lab + 34 * h_i, -1).astype(np.int16)
        sulc_f = subject_dir / "surf" / f"{hemi}.sulc"
        sulc = read_morph_data(str(sulc_f)) if sulc_f.exists() else None
        hemis[hemi] = Hemisphere(surfs, np.asarray(faces, np.int64), lab, sulc)
    return BrainMesh(hemis["lh"], hemis["rh"], name or subject_dir.name, {"source": str(subject_dir)})


def vertex_normals(coords: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted outward unit normals (sign checked against the centroid)."""
    v = coords[faces]
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = np.zeros_like(coords)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.mean(np.sum(n * (coords - coords.mean(0)), 1)) < 0:
        n = -n
    return n
