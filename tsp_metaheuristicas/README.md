# Travelling Salesman Problem (TSP)

Compare Ant Colony Optimization, Tabu Search and Simulated Annealing on
TSPLIB instances. The CLI reports route cost, runtime, convergence and the
gap to a known optimal tour when one is available.

From the repository root:

```bash
python tsp_metaheuristicas/main.py
```

Enter an instance such as `bayg29.tsp`, choose an algorithm and configure
its parameters. The parser supports EUC_2D, GEO and selected EXPLICIT formats.
The current implementation uses dense distance matrices; large instances
can require substantial memory and runtime.
