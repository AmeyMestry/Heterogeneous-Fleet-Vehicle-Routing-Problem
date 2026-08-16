from __future__ import annotations

import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.baseline as B
import src.solution as S
import src.visualization as V
from src.vrp_model import solve_hfvrp

RAW_CUSTOMERS = os.path.join("data", "customers.csv")
RAW_VEHICLES = os.path.join("data", "vehicle.csv")

def prepare_data():
    os.makedirs(B.DATA_DIR, exist_ok=True)

    # customers.csv (keep the useful columns; node 0 is depot)
    src_cust = RAW_CUSTOMERS if os.path.exists(RAW_CUSTOMERS) else \
        os.path.join(B.DATA_DIR, "customers.csv")
    cust = pd.read_csv(src_cust)
    cust.to_csv(os.path.join(B.DATA_DIR, "customers.csv"), index=False)

    # vehicles.csv (normalised header)
    src_veh = RAW_VEHICLES if os.path.exists(RAW_VEHICLES) else \
        os.path.join(B.DATA_DIR, "vehicles.csv")
    veh = pd.read_csv(src_veh)
    veh.columns = [c.strip() for c in veh.columns]
    veh.to_csv(os.path.join(B.DATA_DIR, "vehicles.csv"), index=False)

    customers = B.load_customers()
    D = B.build_distance_matrix(customers)
    B.save_distance_matrix(D, customers["id"].tolist())
    return customers, D


def main():
    t0 = time.time()
    customers, D = prepare_data()
    demand = customers["demand"].to_numpy()
    n_customers = len(customers) - 1
    total_demand = int(demand.sum())
    types = B.load_vehicle_types()

    trips = B.recommend_trips_per_vehicle(total_demand, types, slack=1.25)
    slots = B.expand_fleet(types, trips)
    fleet_cap = sum(s.capacity for s in slots)
    print(f"Customers: {n_customers} | total demand: {total_demand}")
    print(f"Fleet types: {[(t.name, t.capacity, t.count, t.cost_per_km) for t in types]}")
    print(f"Trips/vehicle: {trips} -> {len(slots)} trip slots, "
          f"total capacity {fleet_cap}")

    # baselines
    nn_routes = B.nearest_neighbour(D, demand, types)
    cw_routes = B.clarke_wright(D, demand, types)

    # optimization 
    t_opt = time.time()
    res = solve_hfvrp(D, demand, slots, fixed_cost_per_trip=40.0,
                      time_limit_s=30)
    runtime = time.time() - t_opt
    opt_routes = res["routes"]
    print(f"\nSolver status: {res['status']} | "
          f"objective(cost): {res['total_cost']:.2f} | runtime {runtime:.1f}s")

    # metrics
    nn_s = S.summarize(nn_routes, n_customers)
    cw_s = S.summarize(cw_routes, n_customers)
    opt_s = S.summarize(opt_routes, n_customers)
    for name, s in [("Nearest Neighbor", nn_s),
                    ("Clarke-Wright", cw_s),
                    ("Optimized (OR-Tools)", opt_s)]:
        S.print_summary(name, s)

    summaries = {
        "Nearest Neighbor": nn_s,
        "Clarke-Wright": cw_s,
        "Optimized": opt_s,
    }

    # results 
    os.makedirs(B.RESULTS_DIR, exist_ok=True)
    S.save_optimized_routes(opt_routes)
    S.save_comparison(summaries)

    # attach solver performance to a small side file
    perf = pd.DataFrame([{
        "solver_status": res["status"],
        "objective_cost": round(res["total_cost"], 2),
        "solver_wall_time_ms": res["solver_wall_time_ms"],
        "python_runtime_s": round(runtime, 2),
        "trips_per_vehicle": trips,
        "trip_slots": len(slots),
        "fleet_capacity": fleet_cap,
        "total_demand": total_demand,
    }])
    perf.to_csv(os.path.join(B.RESULTS_DIR, "solver_performance.csv"), index=False)


    V.static_plot(customers, opt_routes,
                  os.path.join(B.RESULTS_DIR, "route_map.png"),
                  title="Optimized HFVRP routes")
    V.static_plot(customers, nn_routes,
                  os.path.join(B.RESULTS_DIR, "baseline_nn_map.png"),
                  title="Baseline (Nearest Neighbor) routes")

    print(f"\nDone in {time.time() - t0:.1f}s. Results in {B.RESULTS_DIR}")
    return summaries


if __name__ == "__main__":
    main()
