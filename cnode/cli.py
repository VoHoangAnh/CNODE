"""Command-line interface.

    cnode synth      --out data/synthetic
    cnode preprocess --config configs/ppmi.yaml --out data/ppmi_cohort
    cnode cv         --config configs/cnode.yaml --data data/ppmi_cohort --out runs/table1
    cnode sweep      --config configs/cnode.yaml --data data/ppmi_cohort --out runs/fig2

    cnode viz export --checkpoint runs/table1/checkpoints/cnode_fold0.pt --data data/ppmi_cohort --out viz/forecasts.json
    cnode viz html   --forecasts viz/forecasts.json --out viz/brain.html
    cnode viz figure --forecasts viz/forecasts.json --out viz/brain.png --years 1 2 3
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from .data.ppmi import PPMIConfig, build_cohort
from .data.synthetic import make_synthetic_cohort
from .models import MODEL_NAMES
from .train import run_cv


def _load_yaml(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _load_mesh(fs_subject):
    from .viz.surface import load_freesurfer_subject, load_fsaverage5
    return load_freesurfer_subject(fs_subject) if fs_subject else load_fsaverage5()


def _add_viz(sub) -> None:
    v = sub.add_parser("viz", help="visualise forecasts on a 3D cortical surface")
    vs = v.add_subparsers(dest="viz_cmd", required=True)

    s = vs.add_parser("export", help="export continuous forecasts (mm) from a CNODE checkpoint")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--data", required=True, help="cohort directory (visits.csv / subjects.csv)")
    s.add_argument("--out", required=True, help="output JSON")
    s.add_argument("--subjects", nargs="+", default=None,
                   help="subject ids (default: the checkpoint fold's held-out subjects)")
    s.add_argument("--extra-years", type=float, default=2.0, help="extrapolate past the last scan")
    s.add_argument("--n-points", type=int, default=41)

    s = vs.add_parser("html", help="interactive 3D viewer (single HTML file)")
    s.add_argument("--forecasts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--title", default="CNODE cortical forecast")
    s.add_argument("--note", default="")
    s.add_argument("--fs-subject", default=None,
                   help="FreeSurfer subject dir for native anatomy (default: fsaverage5)")
    s.add_argument("--surfaces", nargs="+", default=["inflated", "pial"])
    s.add_argument("--max-subjects", type=int, default=None)
    s.add_argument("--inline-js", action="store_true", help="embed plotly.js for offline viewing")

    s = vs.add_parser("figure", help="static 4-view figure per forecast horizon")
    s.add_argument("--forecasts", required=True)
    s.add_argument("--out", required=True, help=".png / .pdf / .svg")
    s.add_argument("--subject", default=None, help="subject id (default: cohort mean)")
    s.add_argument("--years", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    s.add_argument("--measure", choices=["change", "percent", "thickness"], default="change")
    s.add_argument("--surface", default="inflated")
    s.add_argument("--fs-subject", default=None)


def _run_viz(a) -> None:
    from .viz.forecast import export_forecasts, load_forecasts, save_forecasts
    if a.viz_cmd == "export":
        fc = export_forecasts(a.checkpoint, a.data, a.subjects, a.extra_years, a.n_points)
        save_forecasts(fc, a.out)
        print(f"wrote {a.out}: {len(fc['subjects'])} subjects, horizon {fc['grid'][-1]:.2f} y")
    elif a.viz_cmd == "html":
        from .viz.html import render_viewer
        out = render_viewer(load_forecasts(a.forecasts), _load_mesh(a.fs_subject), a.out, a.title,
                            a.note, a.surfaces, a.inline_js, a.max_subjects)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    elif a.viz_cmd == "figure":
        from .viz.static import forecast_figure
        out = forecast_figure(load_forecasts(a.forecasts), _load_mesh(a.fs_subject), a.out, a.subject,
                              a.years, a.measure, a.surface)
        print(f"wrote {out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="cnode", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate a synthetic PPMI-like cohort")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("preprocess", help="build the PPMI cohort from FreeSurfer outputs")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("cv", help="5-fold cross-validation of one or more models (Table I)")
    s.add_argument("--config", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--models", nargs="+", default=None, choices=MODEL_NAMES)
    s.add_argument("--epochs", type=int, default=None, help="override train.epochs")

    s = sub.add_parser("sweep", help="lambda_KL / lambda_C ratio sweep for CNODE (Fig. 2)")
    s.add_argument("--config", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.5, 1, 2, 10])
    s.add_argument("--epochs", type=int, default=None)

    _add_viz(sub)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "synth":
        print(json.dumps(make_synthetic_cohort(a.out, seed=a.seed), indent=2))
    elif a.cmd == "preprocess":
        print(json.dumps(build_cohort(PPMIConfig(**_load_yaml(a.config)), a.out), indent=2))
    elif a.cmd == "cv":
        cfg = _load_yaml(a.config)
        if a.epochs:
            cfg["train"]["epochs"] = a.epochs
        models = a.models or cfg.get("models", ["cnode"])
        print(run_cv(a.data, a.out, models, cfg).to_string(index=False))
    elif a.cmd == "sweep":
        base = _load_yaml(a.config)
        if a.epochs:
            base["train"]["epochs"] = a.epochs
        rows = []
        for r in a.ratios:
            cfg = copy.deepcopy(base)
            # Keep lambda_KL + lambda_C constant (= 2 x base scale) and vary their ratio.
            scale = base["model"]["cnode"].get("lambda_kl", 1.0) + base["model"]["cnode"].get("lambda_c", 1.0)
            lam_c = scale / (1.0 + r)
            cfg["model"]["cnode"].update(lambda_kl=r * lam_c, lambda_c=lam_c)
            cfg["eval"]["save_checkpoints"] = False
            summ = run_cv(a.data, str(Path(a.out) / f"ratio_{r:g}"), ["cnode"], cfg)
            rows.append({"ratio": r, **summ.iloc[0].drop("model").to_dict()})
        df = pd.DataFrame(rows)
        df.to_csv(Path(a.out) / "sweep.csv", index=False)
        print(df.to_string(index=False))
    elif a.cmd == "viz":
        _run_viz(a)


if __name__ == "__main__":
    main()
