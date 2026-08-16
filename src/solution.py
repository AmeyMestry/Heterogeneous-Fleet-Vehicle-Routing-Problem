from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .baseline import RESULTS_DIR


# Metrics
def summarize(routes, n_customers):
    """Aggregate KPIs for one solution."""
    served = set()
    for r in routes:
        served.update(r["stops"])

    total_distance = sum(r["distance_km"] for r in routes)
    total_cost = sum(r["cost"] for r in routes)
    total_load = sum(r["load"] for r in routes)
    total_capacity_used = sum(r["capacity"] for r in routes)

    by_type = {}
    for r in routes:
        t = r["vehicle_type"]
        e = by_type.setdefault(
            t, {"trips": 0, "distance_km": 0.0, "cost": 0.0,
                 "load": 0, "capacity": 0}
        )
        e["trips"] += 1
        e["distance_km"] += r["distance_km"]
        e["cost"] += r["cost"]
        e["load"] += r["load"]
        e["capacity"] += r["capacity"]

    physical = {r["physical_vehicle"] for r in routes}

    return {"num_trips": len(routes),
        "num_physical_vehicles": len(physical),
        "customers_served": len(served),
        "all_served": len(served) == n_customers,
        "total_distance_km": total_distance,
        "total_cost": total_cost,
        "total_load": total_load,
        "fleet_utilization_pct": 100.0 * total_load / total_capacity_used
        if total_capacity_used else 0.0,
        "by_type": by_type,}


def print_summary(name, s):
    print(f"\n {name} ")
    print(f"  customers served      : {s['customers_served']} "
          f"({'ALL' if s['all_served'] else 'INCOMPLETE'})")
    print(f"  trips (routes)        : {s['num_trips']}")
    print(f"  physical vehicles used: {s['num_physical_vehicles']}")
    print(f"  total distance (km)   : {s['total_distance_km']:.2f}")
    print(f"  total cost            : {s['total_cost']:.2f}")
    print(f"  fleet utilization     : {s['fleet_utilization_pct']:.1f}%")
    for t, e in sorted(s["by_type"].items()):
        util = 100.0 * e["load"] / e["capacity"] if e["capacity"] else 0
        print(f"    {t:<7}: {e['trips']} trip(s), "
              f"{e['distance_km']:.1f} km, cost {e['cost']:.1f}, "
              f"util {util:.0f}%")


# Tables / CSV output
def routes_to_frame(routes, solver):
    """One row per route/trip with the ordered stop sequence."""
    rows = []
    for i, r in enumerate(routes, 1):
        rows.append({"solver": solver,
            "route_id": i,
            "vehicle_type": r["vehicle_type"],
            "physical_vehicle": r["physical_vehicle"],
            "capacity": r["capacity"],
            "load": r["load"],
            "utilization_pct": round(100 * r["utilization"], 1),
            "num_stops": len(r["stops"]),
            "distance_km": round(r["distance_km"], 3),
            "cost_per_km": r["cost_per_km"],
            "cost": round(r["cost"], 3),
            "route": "0 -> " + " -> ".join(map(str, r["stops"])) + " -> 0",
        })
    return pd.DataFrame(rows)


def save_optimized_routes(routes, path = None):
    if path is None:
        path = os.path.join(RESULTS_DIR, "optimized_routes.csv")
    routes_to_frame(routes, "optimized").to_csv(path, index=False)
    return path


def comparison_frame(summaries):
    """
    Build the baseline-vs-optimized comparison table.
    `summaries` maps a label ('Nearest Neighbor', 'Clarke-Wright',
    'Optimized') -> summarize() output.
    """
    all_types = sorted({t for s in summaries.values() for t in s["by_type"]})
    rows = []
    for label, s in summaries.items():
        row = {
            "method": label,
            "customers_served": s["customers_served"],
            "all_served": s["all_served"],
            "total_distance_km": round(s["total_distance_km"], 2),
            "total_cost": round(s["total_cost"], 2),
            "fleet_utilization_pct": round(s["fleet_utilization_pct"], 1),
            "trips": s["num_trips"],
            "physical_vehicles": s["num_physical_vehicles"],
        }
        for t in all_types:
            row[f"{t}_trips"] = s["by_type"].get(t, {}).get("trips", 0)
        rows.append(row)
    df = pd.DataFrame(rows)

    # Add % savings of optimized vs each baseline on cost & distance.
    if "Optimized" in summaries:
        opt = summaries["Optimized"]
        def sav(base_cost, opt_cost):
            return round(100.0 * (base_cost - opt_cost) / base_cost, 1) if base_cost else 0.0
        df["cost_saving_vs_this_%"] = [
            sav(s["total_cost"], opt["total_cost"]) for s in summaries.values()
        ]
        df["distance_saving_vs_this_%"] = [
            sav(s["total_distance_km"], opt["total_distance_km"])
            for s in summaries.values()
        ]
    return df


def save_comparison(summaries, path = None):
    if path is None:
        path = os.path.join(RESULTS_DIR, "baseline_vs_optimized.csv")
    comparison_frame(summaries).to_csv(path, index=False)
    return path
