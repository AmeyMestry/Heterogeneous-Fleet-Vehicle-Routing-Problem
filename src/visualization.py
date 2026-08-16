from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# A qualitative, high-contrast palette (repeats if routes exceed length).
PALETTE = [
    "#700c25", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324",
    "#800000", "#aaffc3", "#808000", "#000075", "#a9a9a9", "#e6beff",
    "#ffd8b1", "#00b894", "#d63031", "#0984e3", "#6c5ce7", "#e17055",
]


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def static_plot(customers: pd.DataFrame, routes: List[dict],
                out_path: str, title: str = "HFVRP optimized routes") -> str:
    """Write a Matplotlib PNG of the routes to `out_path`."""
    coord = {int(r.id): (float(r.lon), float(r.lat))
             for r in customers.itertuples()}  # (x=lon, y=lat)
    fig, ax = plt.subplots(figsize=(11, 9))

    # customers faint grey underneath
    ax.scatter([coord[c][0] for c in coord],
               [coord[c][1] for c in coord],
               s=10, color="#cccccc", zorder=1)

    for i, r in enumerate(routes):
        col = _color(i)
        xs = [coord[c][0] for c in r["path"]]
        ys = [coord[c][1] for c in r["path"]]
        ax.plot(xs, ys, "-o", color=col, ms=3, lw=1.4, zorder=2,
                label=f"R{i+1} {r['physical_vehicle']} "
                      f"(L{r['load']}/{r['capacity']})")

    d = customers.loc[customers["id"] == 0].iloc[0]
    ax.scatter([d["lon"]], [d["lat"]], marker="*", s=350,
               color="black", zorder=3, label="Depot")

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
