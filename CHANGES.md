# Changes to the numerical comparisons

## Late-time extrapolation

- `tables/table3_cost.py` and `data/extrapolation_dense/cavity_*.csv` use more closely spaced
  simulation times. On the cavity with loaded Q 5025, the sensitivity error with probes was
  0.5 % at 26.3 ns but exceeded 1 % again as late as 45.98 ns. From the next tested time,
  46.23 ns, it stayed within 1 % through the last time tested. Table III gives 46.3 ns and a
  factor of 37.7 in place of 26.3 ns and 66.4. The tested times leave the upper bounds for the
  other cavity rows unchanged.
- `data/extrapolation_dense/patch.csv` checks the patch at additional times. The 5.3 ns entry
  requires a sensitivity error at most 1 % and an error in the magnitude of S11 at most 0.05 dB.
  The sensitivity alone meets its limit at 2.63 ns, when the magnitude still misses it.
- `data/extrapolation_dense/cells.csv` and `cells_fine.csv` cover the five port couplings and
  the extra times at the weakest coupling. The largest frozen-derivative error on the weak
  port alone rises from 42 % to 69 %. The pencil derivative stays within 1.6 % on that port
  and 2.2 % across all five couplings except at two times, near 31.07 and 49 ns, with errors
  of 4.32 % and 4.94 %. The frozen derivative with probes stays within 3.7 % across the five
  couplings, up from 2.6 % on the shorter list of times.
- `data/extrapolation_dense/restored_term_dense.csv` compares both terms of the variable-projection
  Jacobian at 38 times. The largest error with both terms is 64.83 %, up from 41.33 % at six
  times. `settings_dense.csv` tests eleven changes to the identification settings. The earlier
  52.6 ns limit for reaching 1 % does not hold for all eleven. The `b_noise_*.json` files give
  the decay-rate errors with and without probes at the same noise levels.
- [Study 38](sim/extrapolation_dense/README.md) computes these tables and the Meep comparison.
  `figures/fig_extrapolation.py` continues to plot a subset of the times. Use the dense tables
  for the ranges in Section VI.

## Resonances and the single-pole optimum

- `data/cavity_other_modes.csv` and `sim/cavity_rfx/e4_poles.json` previously included the
  E4-Q300, E4-Q1000 and E4-Q3000 results and poles from an earlier solver revision. That
  revision also loaded two transverse edges at the wire port, so the named revision did not
  reproduce these rows. The E4-Q1000 and E4-Q3000 rows and poles are now computed with rfx
  `fdcbad7` on longer records, and the E4-Q300 rows are removed. Fig. 4 and Table I select H1 and H2 from this file.
- `tables/text_values.csv` uses the closely spaced times of study 36 for the cavity comparison
  and study 37 for the single-pole optimum. Checking every time step gives a largest deviation
  of 4.3 % from the estimate where one mode dominates, compared with 4 % on the shorter list.
  The two additional TM210 resonances beside a slower mode show deviations up to 13.5 %.
  On the three meshes the largest shifts of the single-pole optimum are 0.022, 0.031 and
  0.039 half-width, compared with an earlier overall bound of 0.016. The shift stays within
  0.01 half-width from two decay times, previously reported from 1.5.
- `tables/text_values.csv` checks the change of the error ratio with the mesh for each mode
  (`data/n9_three_mesh/`). It stays below 0.4 % at TM110 from 0.5 mm to 0.125 mm cells, and below
  0.9 % at TM210 and TM120 from 0.5 mm to 0.25 mm cells.

## Patch derivatives and optimization endpoints

- [Study 39](sim/patch_methods/README.md) compares forward AD, the discrete adjoint and central
  differences on the patch at the same simulation times. It uses the records of study 23 and
  `data/patch_reverse_ad.csv`. The table is `data/patch_methods.json`.
- `tools/chains.json` and `tools/reduce_study.py` now use the iteration-120 endpoints and
  trajectories for the four continued paths of study 12. The other four paths end at iteration 80.
  This matches the endpoints distributed in `data/letter/r1/ends.csv` for Fig. R1.
- [REPRODUCE.md](REPRODUCE.md#figures-and-tables) lists every figure and table with its data,
  scripts and studies. The guides record the clean-clone runs of the patch comparison in study 23
  and the PEC boxes in study 29.
