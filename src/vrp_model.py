"""
vrp_model.py
============
Constraint-optimization model for the multi-trip Heterogeneous Fleet VRP,
built and solved with Google OR-Tools (routing library / CP-SAT-backed solver).

Nodes      : 0 = depot, 1..100 = customers.
Vehicles   : each physical truck is expanded into several "trip slots"
             (multi-trip).
Capacity   : each slot carries a capacity dimension; the sum of the demands
             on a trip may not exceed the slot's capacity.
Objective  : minimise total transport cost
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from .baseline import TripSlot, _route_record

# Scale factor: distances (km, ~2 decimals meaningful) -> integers.
COST_SCALE = 100


def solve_hfvrp(D, demand, slots, fixed_cost_per_trip = 40.0, time_limit_s = 30,
    first_solution = "PATH_CHEAPEST_ARC",
    metaheuristic = "GUIDED_LOCAL_SEARCH",
    log = False,):
    """
    Build and solve the multi-trip HFVRP.

    Parameters
    D        : (n x n) distance matrix in km.
    demand   : length-n array (demand[0] == 0 for the depot).
    slots    : expanded trip slots (from baseline.expand_fleet).
    fixed_cost_per_trip : dispatch cost added when a slot is used at all.
    time_limit_s        : solver wall-clock budget.
    """
    n = len(demand)
    num_vehicles = len(slots)
    depot = 0

    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    # Arc cost: one registered callback per distinct cost_per_km
    # cost(i,j) for a vehicle = round(distance_km(i,j) * cost_per_km * SCALE)
    rate_to_cb: Dict[float, int] = {}
    for slot in slots:
        rate = slot.cost_per_km
        if rate not in rate_to_cb:
            def make_cb(r):
                def cb(from_index, to_index):
                    i = manager.IndexToNode(from_index)
                    j = manager.IndexToNode(to_index)
                    return int(round(D[i, j] * r * COST_SCALE))
                return cb
            rate_to_cb[rate] = routing.RegisterTransitCallback(make_cb(rate))

    for v, slot in enumerate(slots):
        routing.SetArcCostEvaluatorOfVehicle(rate_to_cb[slot.cost_per_km], v)
        if fixed_cost_per_trip > 0:
            routing.SetFixedCostOfVehicle(
                int(round(fixed_cost_per_trip * COST_SCALE)), v
            )

    # Capacity dimension
    def demand_cb(from_index):
        node = manager.IndexToNode(from_index)
        return int(demand[node])

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    capacities = [int(s.capacity) for s in slots]
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,                 # no slack
        capacities,        # per-vehicle (per-slot) capacity
        True,              # start cumul at zero
        "Capacity",
    )

    # Search parameters 
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = getattr(
        routing_enums_pb2.FirstSolutionStrategy, first_solution
    )
    params.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic, metaheuristic
    )
    params.time_limit.FromSeconds(time_limit_s)
    params.log_search = log

    solution = routing.SolveWithParameters(params)
    if solution is None:
        return {"status": "NO_SOLUTION", "routes": [], "total_cost": None}

    # Extract routes
    routes: List[dict] = []
    for v in range(num_vehicles):
        index = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue  # unused slot
        path = [manager.IndexToNode(index)]
        while not routing.IsEnd(index):
            index = solution.Value(routing.NextVar(index))
            path.append(manager.IndexToNode(index))
        load = int(sum(demand[c] for c in path))
        routes.append(_route_record(path, slots[v], D, load))

    total_distance = sum(r["distance_km"] for r in routes)
    total_cost = sum(r["cost"] for r in routes)

    status_map = {
        0: "ROUTING_NOT_SOLVED", 1: "ROUTING_SUCCESS",
        2: "ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED",
        3: "ROUTING_FAIL", 4: "ROUTING_FAIL_TIMEOUT", 5: "ROUTING_INVALID",
    }
    return {
        "status": status_map.get(routing.status(), str(routing.status())),
        "routes": routes,
        "total_cost": total_cost,
        "total_distance": total_distance,
        "objective": solution.ObjectiveValue() / COST_SCALE,
        "solver_wall_time_ms": routing.solver().WallTime(),
    }
