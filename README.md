# Applied AI Benchmarks

Python experiments in supervised learning, combinatorial optimisation and
adversarial search by **Murilo Silva**. Originally developed as coursework;
this repository is a research and learning portfolio, not a production credit system.

## Projects

| Directory | Problem | Methods |
|---|---|---|
| `Aprendizado_supervisionado/` | Binary classification with class imbalance | Random Forest, logistic regression, linear SVM, MLP, KNN, majority baseline |
| `tsp_metaheuristicas/` | Travelling Salesman Problem | Ant Colony Optimization, Tabu Search, Simulated Annealing |
| `MinMax/` | Tic-tac-toe | Exhaustive minimax search |

## Quick start

Use Python 3.12. Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python Aprendizado_supervisionado/main.py --demo --output results/demo
python -m unittest discover -s tests -v
```

The demo uses deterministic synthetic data and does not require private credit
records. It writes validation scores and an independent test report. Its
scores are not comparable to the original credit dataset.

## Supervised learning

Run on a local CSV with numeric features, an ID column and binary target Y:

```bash
python Aprendizado_supervisionado/main.py --dataset /path/to/dataset.csv --output results/credit
```

The revised experiment uses a seeded, stratified 60/20/20 training,
validation and final test split. Candidate models and Random Forest
hyperparameters are selected using validation macro-F1. The selected model is
refitted on training plus validation data, then evaluated once on the held-out
test data. Scaling is performed inside scikit-learn pipelines. A majority
baseline makes class imbalance explicit.

### Original experiment (historical results)

The original coursework reports 219,984 observations and 672 features,
with 20.48% in the minority class. Its CSV files are retained for provenance.
The original Random Forest macro-F1 was 0.6112 and the tuned score 0.6276.
However, the original procedure reused test data for selection, so these
numbers **are not unbiased held-out performance estimates**. They have not
been reproduced with the revised protocol. The original dataset is not
versioned, and its precise provenance and label semantics need confirmation.
Do not use this project for operational lending decisions. Bias/fairness,
calibration, data quality, domain-specific validation and monitoring would
be required before deployment.

## Optimisation and search

```bash
python tsp_metaheuristicas/main.py
python MinMax/MinMax.py
```

The TSP experiment compares solution quality, computation time and optimality
gap on TSPLIB benchmarks. The original bayg29 example reported costs of 1664
(ACO), 1658 (Tabu) and 1684 (SA), against a known optimum of 1610. These
historical single-run results are illustrative, not a statistical comparison.
The algorithms use dense matrices; runtime and memory limit scalability.
Repeated seeded trials and equal computational budgets would improve comparison.

Minimax evaluates terminal game states and reports visited nodes and decision
time. It is an educational demonstration of exhaustive search.

## Testing and limits

The test suite checks data splitting, independent holdout evaluation,
synthetic data execution, minimax and route/cost invariants. GitHub Actions
runs the suite and demo on pushes and pull requests. This demonstrates
reproducible experimentation, not certification of production readiness.

See [the original Portuguese documentation](README.pt.md) for the full
historical report. The original result CSVs remain unchanged. The legacy helper modules for the original coursework are preserved for reference; the supported entry point for the corrected experiment is main.py.
