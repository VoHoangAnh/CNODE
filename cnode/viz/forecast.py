"""Export continuous CNODE forecasts (in mm) from a trained checkpoint, ready for plotting.

For every requested subject the model sees the context visits (all but the last
``n_forecast``, exactly as in evaluation), then the latent ODE is integrated on a dense
grid from the first visit to ``last visit + extra_years``. Everything is mapped back from
z-scores to millimetres of cortical thickness with the fold's normaliser.

By default only the fold's held-out (test) subjects are exported, so the pictures show
genuine forecasts rather than reconstructions of training data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.dataset import LongitudinalDataset, Normalizer, collate, load_subjects
from ..data.freesurfer import DK_REGIONS
from ..models import build_model

FORMAT_VERSION = 1


def load_checkpoint(path: str | Path, device: str = "cpu"):
    """Rebuild a CNODE / Neural ODE model and its normaliser from a ``run_cv`` checkpoint."""
    ck = torch.load(str(path), map_location=device, weights_only=False)
    if ck["model"] not in ("cnode", "neural_ode"):
        raise ValueError(f"Continuous trajectories need a CNODE/Neural ODE checkpoint, got '{ck['model']}'")
    D, cond_dim = len(ck["feature_names"]), len(ck["volume_names"]) + 2
    model = build_model(ck["model"], D, cond_dim, ck["config"]["model"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, Normalizer.from_state(ck["normalizer"]), ck


def _region_names(feature_names: Sequence[str]) -> List[str]:
    if len(feature_names) == 2 * len(DK_REGIONS):
        return [f"{h}-{r}" for h in ("lh", "rh") for r in DK_REGIONS]
    return list(feature_names)


@torch.no_grad()
def export_forecasts(checkpoint: str | Path, data_dir: str | Path,
                     subjects: Optional[Sequence[str]] = None, extra_years: float = 2.0,
                     n_points: int = 41, n_aligned_bins: int = 25, device: str = "cpu") -> Dict:
    """Return a JSON-serialisable dict with per-subject trajectories and two cohort summaries.

    Cohort summaries:
      * ``cohort_elapsed`` -- mean trajectory over subjects vs. years since baseline;
      * ``cohort_aligned`` -- mean predicted thickness binned by aligned disease time
        t~ = tau_i + gamma_i * t (Eq. 2), i.e. the population disease course CNODE learned.
    """
    model, norm, ck = load_checkpoint(checkpoint, device)
    all_subjects, feat_names, _ = load_subjects(data_dir)
    if list(feat_names) != list(ck["feature_names"]):
        raise ValueError("Feature columns in data_dir differ from those the checkpoint was trained on.")
    wanted = list(subjects) if subjects else list(ck.get("test_subjects") or [s.sid for s in all_subjects])
    by_id = {s.sid: s for s in all_subjects}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise KeyError(f"Subjects not found in {data_dir}: {missing[:5]}")
    raw = [by_id[w] for w in wanted]
    nf = int(ck.get("n_forecast", 1))
    ds = LongitudinalDataset(norm.transform(raw), nf)

    horizon = float(max(s.times[-1] for s in raw) + extra_years)
    out_subjects = []
    trajs, aligned = [], []
    for i, s in enumerate(raw):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate([ds[i]]).items()}
        tau, gamma = model.alignment(batch)
        grid, t_al, traj = model.trajectory(batch, horizon, n_points)
        pred_obs = model.predict(batch)
        traj_mm = norm.inverse_x(traj[0].cpu().numpy())
        pred_mm = norm.inverse_x(pred_obs[0].cpu().numpy())
        trajs.append(traj_mm)
        aligned.append(t_al[0].cpu().numpy())
        target = batch["target"][0].cpu().numpy()
        err = np.abs(pred_mm - s.X)[target].mean(0) if target.any() else np.zeros(s.X.shape[1])
        out_subjects.append({
            "id": s.sid,
            "age": float(s.M[0]), "sex": int(round(float(s.M[1]))),
            "tau": float(tau[0]), "gamma": float(gamma[0]),
            "obs_times": s.times.round(4).tolist(),
            "is_target": target.astype(bool).tolist(),
            "obs": np.round(s.X, 4).tolist(),
            "pred_at_obs": np.round(pred_mm, 4).tolist(),
            "target_abs_error": np.round(err, 4).tolist(),
            "aligned_grid": np.round(t_al[0].cpu().numpy(), 4).tolist(),
            "traj": np.round(traj_mm, 4).tolist(),
        })

    grid_np = grid.cpu().numpy()
    trajs_np, aligned_np = np.stack(trajs), np.stack(aligned)          # (N, T, D), (N, T)
    payload = {
        "format_version": FORMAT_VERSION,
        "model": ck["model"],
        "checkpoint": str(checkpoint),
        "units": "mm",
        "feature_names": list(feat_names),
        "region_names": _region_names(feat_names),
        "grid": np.round(grid_np, 4).tolist(),
        "subjects": out_subjects,
        "cohort_elapsed": {"grid": np.round(grid_np, 4).tolist(),
                           "traj": np.round(trajs_np.mean(0), 4).tolist(),
                           "n": len(raw)},
        "cohort_aligned": _bin_by_aligned_time(trajs_np, aligned_np, n_aligned_bins),
    }
    return payload


def _bin_by_aligned_time(trajs: np.ndarray, aligned: np.ndarray, n_bins: int, min_count: int = 3) -> Dict:
    """Average predicted thickness in bins of aligned disease time t~."""
    t, x = aligned.reshape(-1), trajs.reshape(-1, trajs.shape[-1])
    lo, hi = np.percentile(t, [2, 98])
    if not np.isfinite(lo) or hi - lo < 1e-6:
        return {"grid": [], "traj": [], "count": []}
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.digitize(t, edges) - 1
    centers, means, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        # Count distinct subjects contributing to the bin, not grid points.
        n_subj = int(np.unique(np.nonzero(m.reshape(aligned.shape))[0]).size)
        if n_subj >= min_count:
            centers.append(0.5 * (edges[b] + edges[b + 1]))
            means.append(x[m].mean(0))
            counts.append(n_subj)
    return {"grid": np.round(centers, 4).tolist(), "traj": np.round(np.array(means), 4).tolist(),
            "count": counts}


def save_forecasts(payload: Dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def load_forecasts(path: str | Path) -> Dict:
    with open(path) as fh:
        return json.load(fh)
