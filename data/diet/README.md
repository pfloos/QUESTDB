# QUEST diet subsets

These are the historical 824-state candidate pool and 50-state selected subset,
refreshed against the current canonical MAIN reference energies and method values.
The original membership, order, and stable transition IDs are preserved. The
refresh does **not** rerun the genetic algorithm or claim a newly optimized diet.

- [Membership and changes](../audits/diet-membership-crosswalk.json): historical
  revision, file hashes, source-state matching evidence, and changed values.
- [Current statistics](current-statistics.json): MAE, MSE, RMSE (eV), and method
  counts at the same fixed membership. Molecule counts distinguish canonical
  molecule IDs from differently spelled or geometry-specific source labels.
- The three original `.out` files preserve the historical optimization and
  analysis logs; use the current statistics for the refreshed values.

Run from the repository root:

```sh
python -P scripts/refresh_diet_subsets.py --write
python -P scripts/refresh_diet_subsets.py --check
```

Future refreshes use stable transition IDs, not state ordering. The 50-state
diet remains a strict subset of the 824-state candidate pool.
