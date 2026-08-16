"""
Two classic baseline heuristics used as a point of comparison:
    - Nearest Neighbour (NN)
    - Clarke & Wright Savings (CW)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

# Data structures
@dataclass
class VehicleType:
    name: str
    capacity: int
    count: int        
    cost_per_km: float


@dataclass
class TripSlot:
    slot_id: int
    type_name: str
    capacity: int
    cost_per_km: float
    physical_vehicle: str   

# Loading
def load_customers(path: str | None = None):
    if path is None:
        path = os.path.join(DATA_DIR, "customers.csv")
    df = pd.read_csv(path)
    df = df.sort_values("id").reset_index(drop=True)
    return df


def load_vehicle_types(path: str | None = None):
    if path is None:
        path = os.path.join(DATA_DIR, "vehicles.csv")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    types: List[VehicleType] = []
    for _, r in df.iterrows():
        types.append(VehicleType(name=str(r["vehicle type"]).strip().capitalize(),
                capacity=int(r["capacity"]),
                count=int(r["no. of vehicles"]),
                cost_per_km=float(r["cost_per_km"]),
            )
        )
    return types


# Distance matrix (Haversine, great-circle km)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0088  # mean Earth radius (km)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def build_distance_matrix(customers):
    lat = customers["lat"].to_numpy()
    lon = customers["lon"].to_numpy()
    n = len(customers)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine(lat[i], lon[i], lat[j], lon[j])
            D[i, j] = D[j, i] = d
    return D


def save_distance_matrix(D, ids, path=None):
    if path is None:
        path = os.path.join(DATA_DIR, "distance_matrix.csv")
    pd.DataFrame(D, index=ids, columns=ids).to_csv(path, float_format="%.6f")
    return path


# Fleet expansion (multi-trip)
def expand_fleet(types, trips_per_vehicle):
    slots: List[TripSlot] = []
    sid = 0
    for t in types:
        for v in range(t.count):
            phys = f"{t.name}#{v + 1}"
            for _ in range(trips_per_vehicle):
                slots.append(TripSlot(sid, t.name, t.capacity, t.cost_per_km, phys))
                sid += 1
    return slots


def recommend_trips_per_vehicle(total_demand, types, slack = 1.25):
    per_round = sum(t.capacity * t.count for t in types)
    need = math.ceil(slack * total_demand / per_round)
    return max(need, 1)


# Naive multi-trip fleet cycler (used by both baselines)
class FleetCycler:

    def __init__(self, types):
        self.vehicles = []  # (type_name, capacity, cost_per_km, physical_name)
        for t in types:
            for v in range(t.count):
                self.vehicles.append((t.name, t.capacity, t.cost_per_km, f"{t.name}#{v + 1}"))
        self._k = 0

    def next_of_type(self, type_name):
        matches = [v for v in self.vehicles if v[0] == type_name]
        v = matches[self._k % len(matches)]
        self._k += 1
        return v

    def next_round_robin(self):
        v = self.vehicles[self._k % len(self.vehicles)]
        self._k += 1
        return v


def cheapest_type_for_load(types, load):
    """Cheapest (per-km) vehicle type able to carry `load`."""
    feasible = [t for t in types if t.capacity >= load]
    if not feasible:
        raise RuntimeError(f"No vehicle type can carry load {load}.")
    return min(feasible, key=lambda t: (t.cost_per_km, t.capacity))


# Baseline 1 — Nearest Neighbour (capacity-limited, multi-trip)
def nearest_neighbour(D, demand, types):
    """
    Greedy nearest-neighbour construction with a naive round-robin fleet.
    """
    n = len(demand)
    unserved = set(range(1, n))
    cycler = FleetCycler(types)

    routes = []
    while unserved:
        type_name, cap, cpk, phys = cycler.next_round_robin()
        cap_left = cap
        cur = 0
        path = [0]
        load = 0
        while True:
            cand = [c for c in unserved if demand[c] <= cap_left]
            if not cand:
                break
            nxt = min(cand, key=lambda c: D[cur, c])
            path.append(nxt)
            load += int(demand[nxt])
            cap_left -= int(demand[nxt])
            unserved.discard(nxt)
            cur = nxt
        path.append(0)
        if len(path) > 2:
            routes.append(_record(path, type_name, cap, cpk, phys, D, load))
    return routes


# Baseline 2 — Clarke & Wright Savings (then packed onto the fleet)
def clarke_wright(D, demand, types):
    """
    Classic Clarke & Wright parallel savings algorithm.
    """
    n = len(demand)
    max_cap = max(t.capacity for t in types)

    # Each customer starts on its own route.
    route_of = {c: [c] for c in range(1, n)}
    load_of = {c: int(demand[c]) for c in range(1, n)}
    endpoints = {c: (c, c) for c in range(1, n)}  # (first, last) customer

    # Savings s(i,j) = d(0,i) + d(0,j) - d(i,j)
    savings = []
    for i in range(1, n):
        for j in range(i + 1, n):
            savings.append((D[0, i] + D[0, j] - D[i, j], i, j))
    savings.sort(reverse=True)

    def find_route(c):
        for rid, path in route_of.items():
            if c in (path[0], path[-1]):
                return rid
        return None

    for _, i, j in savings:
        ri, rj = find_route(i), find_route(j)
        if ri is None or rj is None or ri == rj:
            continue
        pi, pj = route_of[ri], route_of[rj]
        if load_of[ri] + load_of[rj] > max_cap:
            continue
        # i and j must be endpoints to merge exteriorly
        merged = None
        if pi[-1] == i and pj[0] == j:
            merged = pi + pj
        elif pi[0] == i and pj[-1] == j:
            merged = pj + pi
        elif pi[-1] == i and pj[-1] == j:
            merged = pi + pj[::-1]
        elif pi[0] == i and pj[0] == j:
            merged = pi[::-1] + pj
        if merged is None:
            continue
        route_of[ri] = merged
        load_of[ri] = load_of[ri] + load_of[rj]
        del route_of[rj]
        del load_of[rj]

    # Assign each merged route to the cheapest feasible vehicle type.
    finished = list(route_of.values())
    finished.sort(key=lambda p: -sum(int(demand[c]) for c in p))

    cycler = FleetCycler(types)
    routes: List[dict] = []
    for path in finished:
        load = sum(int(demand[c]) for c in path)
        vt = cheapest_type_for_load(types, load)
        _, cap, cpk, phys = cycler.next_of_type(vt.name)
        full = [0] + path + [0]
        routes.append(_record(full, vt.name, cap, cpk, phys, D, load))
    return routes


# Shared helpers
def _route_distance(path, D):
    return float(sum(D[path[k], path[k + 1]] for k in range(len(path) - 1)))


def _record(path, type_name, capacity, cost_per_km, physical, D, load):
    """Build a route record from explicit fields."""
    dist = _route_distance(path, D)
    return {
        "vehicle_type": type_name,
        "physical_vehicle": physical,
        "capacity": int(capacity),
        "cost_per_km": float(cost_per_km),
        "load": int(load),
        "utilization": load / capacity if capacity else 0.0,
        "distance_km": dist,
        "cost": dist * cost_per_km,
        "stops": [c for c in path if c != 0],
        "path": path,
    }


def _route_record(path, slot, D, load):
    """Build a route record from a TripSlot (used by the OR-Tools model)."""
    return _record(path, slot.type_name, slot.capacity, slot.cost_per_km,
                   slot.physical_vehicle, D, load)
