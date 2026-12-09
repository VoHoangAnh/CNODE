"""Visualisation of CNODE forecasts on 3D cortical surfaces.

Typical use::

    from cnode.viz import export_forecasts, load_fsaverage5, render_viewer, forecast_figure
    fc = export_forecasts("runs/x/checkpoints/cnode_fold0.pt", "data/ppmi_cohort")
    mesh = load_fsaverage5()
    render_viewer(fc, mesh, "brain.html")          # interactive, opens in any browser
    forecast_figure(fc, mesh, "fig.png")           # static grid for papers
"""

from .forecast import export_forecasts, load_forecasts, save_forecasts
from .html import render_viewer
from .static import forecast_figure
from .surface import BrainMesh, load_freesurfer_subject, load_fsaverage5

__all__ = ["export_forecasts", "load_forecasts", "save_forecasts", "render_viewer",
           "forecast_figure", "BrainMesh", "load_fsaverage5", "load_freesurfer_subject"]
