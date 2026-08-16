# Heterogeneous Fleet Vehicle Routing Problem (HFVRP)

A constraint-optimization project that solves a **Heterogeneous Fleet Vehicle Routing Problem (HFVRP)** for **100 customers and 1 depot in Mumbai** using **Google OR-Tools**.

The project compares **Nearest Neighbour**, **Clarke & Wright Savings**, and an optimized **OR-Tools** solution based on transportation cost, distance, vehicle capacity, and fleet utilization.

## Problem

The objective is to find cost-efficient delivery routes while:

- Visiting every customer exactly once
- Starting and ending each trip at the depot
- Respecting vehicle capacity
- Selecting suitable vehicle types
- Minimizing total transportation cost

### Fleet

- **Small:** Capacity 25 | 2 vehicles | 1.2/km
- **Medium:** Capacity 30 | 2 vehicles | 1.5/km
- **Large:** Capacity 50 | 1 vehicle | 2.0/km

Total customer demand is **488 units**, while the fleet's single-trip capacity is **160 units**. Therefore, the project uses a **multi-trip VRP**, allowing vehicles to return to the depot and reload.

## Optimization Approach

The model uses **Google OR-Tools Routing Solver** with:

- Vehicle-specific capacity and cost
- Capacity constraints
- Fixed dispatch cost
- Path Cheapest Arc initial solution
- Guided Local Search

### Baselines

1. **Nearest Neighbour** — greedy nearest feasible customer selection.
2. **Clarke & Wright Savings** — route merging based on distance savings.

## Results

The optimized OR-Tools solution achieved the lowest transportation cost:

- **Cost:** 853.4
- **Distance:** 606.8 km
- **Fleet utilization:** 99.6%
- **Customers served:** 100/100
- **Cost reduction:** ~21% vs Nearest Neighbour
- **Cost reduction:** ~8% vs Clarke-Wright
- **Vehicle mix:** 8 Small, 3 Medium, 4 Large trips


## Project Structure

```text
HFVRP/
├── data/
│   ├── customers.csv
│   ├── vehicles.csv
│   └── distance_matrix.csv
├── src/
│   ├── vrp_model.py
│   ├── visualization.py
│   ├── run_all.py
│   └── baseline.py
├── notebooks/
│   ├── baseline_solution.ipynb
│   ├── hfvrp_optimization.ipynb
│   └── solution_analysis.ipynb
├── results/
├── requirements.txt
└── README.md