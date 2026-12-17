"""Execute a study and its prerequisites in the selected local solver environments."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from check_chains import ROOT, check


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def execute(step):
    profile = step["environment"]
    python = os.environ.get(profile.upper().replace("-", "_") + "_PYTHON", sys.executable)
    env = dict(os.environ)
    device = "cuda" if profile.endswith("-gpu") else "cpu"
    platforms = "cuda,cpu" if device == "cuda" else "cpu"
    solver = profile.split("-")[0]
    checkout = ROOT / "software" / ("rfx-" + solver)
    candidate = lambda name: str(ROOT / "software" / ("rfx-" + name))
    ident = candidate("identification")
    env.update(JAX_PLATFORMS=platforms, JAX_ENABLE_X64="true" if device == "cpu" else "false",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", JOB_ID="local", COMPUTE_NODE="local",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               N8_IDENT_PYTHONPATH=ident, N9_IDENT_PYTHONPATH=ident, N9_PLAIN_PYTHONPATH=candidate("cavity"), N5_GPU="1",
               RUN_TIMEOUT=env.get("RUN_TIMEOUT", "168h"), N11_RN_FORM="amended",
               N11_RN_STEP_DIVISORS="1", N2_ROOT="runs/residue",
               N2_COMMON="sim/n2_residue_term/inputs", N2_ACQUISITION=candidate("patch"),
               R28_ROOT="runs/square", N10_IDENTIFY_BOUND_GIB="24",
               RFX_OPENEMS_COMMIT="2000574e8785667a4ad107ad32a304a5034d872a",
               N1_ACQ_SHA="4c7bbf2fb07ca139ed470b1353164e48cfa6386d")
    if profile != "analysis":
        env["ACC_SOURCE_SHA"] = env["N7_SOURCE_COMMIT"] = env["N12_SOURCE_COMMIT"] = revision(ROOT)
    if solver in ("boxes", "cavity", "design", "patch", "identification", "extrapolation"):
        env["REPRO_RFX_CHECKOUT"] = env["PYTHONPATH"] = str(checkout)
        env["RFX_SOURCE_SHA"] = revision(checkout)
        if solver == "design":
            env["N10_RFX_SHA"] = env["RFX_SOURCE_SHA"]
    if Path(ident).is_dir():
        env["N7_RFX_COMMIT"] = env["IDENT_REV"] = revision(ident)
    if solver == "identification":
        env["REPRO_RFX_CHECKOUT"] = candidate("cavity")
    if solver == "extrapolation":
        env["EXTRAP_REV"] = env["RFX_SOURCE_SHA"]
    env.update(step.get("env", {}))
    argv = shlex.split(step["command"])[1:]
    argv = [env.get("IDENTIFICATION_PYTHON", sys.executable) if w == "IDENTIFICATION_PYTHON" else w for w in argv]
    for path in step["inputs"]:
        if not (ROOT / path).exists():
            raise FileNotFoundError(path)
    if "R28_OUT" in env:
        (ROOT / env["R28_OUT"]).mkdir(parents=True, exist_ok=True)
    result = subprocess.run([python, *argv], cwd=ROOT, env=env)
    if result.returncode not in step.get("exit_codes", [0]):
        result.check_returncode()
    for path in step["outputs"]:
        if not (ROOT / path).exists():
            raise FileNotFoundError(f"Missing output {path} after {step['command']}")


def main():
    studies = json.loads((ROOT / "tools/chains.json").read_text())["studies"]
    check(studies)
    index = {s["id"]: s for s in studies}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=list(index))
    parser.add_argument("--list", action="store_true", help="show commands without running them")
    parser.add_argument("--only", action="store_true", help="use previously generated prerequisite files")
    parser.add_argument("--resume", action="store_true", help="skip a step whose outputs all exist")
    args = parser.parse_args()
    done = set()

    def run(name):
        if name in done:
            return
        study = index[name]
        if not args.only:
            for dep in study["requires"]:
                run(dep)
        if study.get("missing"):
            print(f"Incomplete {name} — {study['missing']}", file=sys.stderr)
        for step in study["steps"]:
            print(name, step["environment"], step.get("env", {}), step["command"], flush=True)
            if args.resume and step["outputs"] and all((ROOT / path).exists() for path in step["outputs"]):
                print(name, "outputs present, step skipped", flush=True)
                continue
            if not args.list:
                execute(step)
        done.add(name)

    if not args.list:
        (ROOT / "runs").mkdir(exist_ok=True)
    for name in args.study:
        run(name)


if __name__ == "__main__":
    main()
