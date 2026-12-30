# Changes since the first release

**Simulation times.** Section VI, Table III, Section IV-A, and the single-pole optimum of Section VII-A use more closely spaced simulation times
(studies [36](sim/error_every_step/README.md), [37](sim/one_pole_dense/README.md), and [38](sim/extrapolation_dense/README.md)).
The values in the text follow these times:

| Quantity | First release | Now |
|---|---|---|
| Largest deviation from the estimate where one mode dominates | 4% | 4.3% |
| Cavity with a loaded Q of 5025, time from which the extrapolated sensitivity stays within 1% | 26.3 ns | 46.3 ns |
| Same cavity, reduction in simulation time | 66.4 | 37.7 |
| Largest error of the frozen derivative on the weakly coupled port alone | 42% | 69% |
| Largest shift of the single-pole optimum | 0.016 half-width | 0.039 half-width, on the finest mesh |

**Higher modes.** The two cavities with a slower neighboring mode are computed with the same rfx revision as the other cavities.
The dependence of the error ratio on the mesh is given for each mode.

**Added studies.** [33](sim/coupled_resonator_filters/README.md) coupled-resonator filters,
[34](sim/extrapolation/README.md) the second term of the variable-projection Jacobian,
[35](sim/openems/README.md) extrapolation from the port signals in openEMS, and
[39](sim/patch_methods/README.md) three differentiation methods on the patch.
