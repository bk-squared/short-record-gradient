# Cavity setup support for the energy calculation

`h_smoke.py` is the setup helper retained by the energy/tangent acquisition in [the parent folder](../README.md).
It builds and profiles the wire-coupled cavity.
Use the parent's rfx `fdcbad7`, JAX 0.10.2 and NumPy/SciPy environment.

For the paper comparison, run the parent's `energy_stop.py` command. This helper is imported by that command.
Its optional standalone arguments are `--out` (new profile directory), `--dry-run` (geometry only),
`--precision-policy` (an original precision-policy JSON, not distributed), `--record-ns` (pilot duration,
default 48 ns), and `--profile-steps` (timing prefix length, default 16384).
`--rfx-checkout` is the public source checkout at `fdcbad7`, for example `software/rfx-cavity`.
The helper writes setup, pole and timing diagnostics under `--out`.
