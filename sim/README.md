# Simulation inputs

Start with [the reproduction guide](../REPRODUCE.md). Each folder below explains its paper comparison, software,
inputs and outputs. A folder with missing preparation inputs is explicitly identified as incomplete.
The distributed numerical checks require no solver; raw time records are not replaced by reduced CSVs.

| Folder | Instructions |
|---|---|
| `cavity_rfx/` | [Read the instructions](cavity_rfx/README.md) |
| `common/` | [Read the instructions](common/README.md) |
| `end_criteria/` | [Read the instructions](end_criteria/README.md) |
| `extrapolation/` | [Read the instructions](extrapolation/README.md) |
| `filter_one_pole/` | [Read the instructions](filter_one_pole/README.md) |
| `meep_2d/` | [Read the instructions](meep_2d/README.md) |
| `meep_fd_adjoint/` | [Read the instructions](meep_fd_adjoint/README.md) |
| `n12_alpha_from_record/` | [Read the instructions](n12_alpha_from_record/README.md) |
| `n13_ad_differences/` | [Read the instructions](n13_ad_differences/README.md) |
| `n13_differences/` | [Read the instructions](n13_differences/README.md) |
| `n2_residue_term/` | [Read the instructions](n2_residue_term/README.md) |
| `n6_stop_rule/` | [Read the instructions](n6_stop_rule/README.md) |
| `n7_ring/` | [Read the instructions](n7_ring/README.md) |
| `n9_three_mesh/` | [Read the instructions](n9_three_mesh/README.md) |
| `n9_three_mesh/diag_rank/` | [Read the instructions](n9_three_mesh/diag_rank/README.md) |
| `n9_three_mesh/noport/` | [Read the instructions](n9_three_mesh/noport/README.md) |
| `native_stops/` | [Read the instructions](native_stops/README.md) |
| `numbers_recompute/` | [Read the instructions](numbers_recompute/README.md) |
| `openems/` | [Read the instructions](openems/README.md) |
| `patch_notch_rfx/` | [Read the instructions](patch_notch_rfx/README.md) |
| `round35_extrapfd/` | [Read the instructions](round35_extrapfd/README.md) |
| `round36_pencilad/` | [Read the instructions](round36_pencilad/README.md) |
| `single_pole/` | [Read the instructions](single_pole/README.md) |
| `table1/` | [Read the instructions](table1/README.md) |
| `two_pole_circular/` | [Read the instructions](two_pole_circular/README.md) |
| `two_pole_square/` | [Read the instructions](two_pole_square/README.md) |
| `twopole_model/` | [Read the instructions](twopole_model/README.md) |
| `twopole_square/` | [Read the instructions](twopole_square/README.md) |

The [energy-calculation setup helper](end_criteria/r21_support/README.md) is imported by its parent study.

Use the source revisions and separate Python environments in [environments](../environments/README.md).
All command examples use relative paths from the repository root unless stated otherwise.
Run outputs belong under `runs/`; the distributed `data/` files are the comparison targets.
