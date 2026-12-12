# Cavity setup support for the energy calculation

`h_smoke.py` is the setup helper retained by the energy/tangent acquisition in [the parent folder](../README.md).
It builds and profiles the wire-coupled cavity; it does not produce Fig. 5 or Table II on its own.
Use the parent's rfx `fdcbad7`, JAX 0.10.2 and NumPy/SciPy environment.
The measured original hardware and wall time of a separate helper run were not recorded.

For the paper comparison, run the parent's `energy_stop.py` command. This helper is imported by that command.
Its optional standalone arguments are `--out` (new profile directory), `--dry-run` (geometry only),
`--precision-policy` (an original precision-policy JSON, not distributed), `--record-ns` (pilot duration,
default 48 ns), and `--profile-steps` (timing prefix length, default 16384).
`--rfx-checkout` is the public source checkout at `fdcbad7`, for example `software/rfx-cavity`.
The helper writes setup, pole and timing diagnostics under `--out`; none corresponds to a standalone distributed figure CSV.
The original policy-input preparation is not present, so a complete independent profile invocation is not established.
