# Autoresearch log: new-user single-trial retrieval

Harness: `scripts/benchmark.py` (read-only during the loop; protocol in its docstring).
Editable method: `src/bci/research/method.py`. Metric = mean over dev users sub-08..10 of
0.5 x (zero-label Top-1 + one-minute-calibration Top-1), single trials, 200-way, %.
Fixed budget of 9,000 optimiser steps (about 10 min uncontended). Chance = 0.5. Full LOSO + test set reserved for confirmation.
Regression gate: `PYTHONPATH=src pytest -q tests` (baseline 19 passed, 1 skipped).

| # | commit | metric | zero | cal300 | status | description |
|---|---|---|---|---|---|---|
