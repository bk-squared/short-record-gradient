"""Check both source revisions and compare identifications of the same pilot."""
import argparse
import json
import os
from shutil import copyfile
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=["0p5", "0p25", "0p167"], required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=Path(__file__).parent/"inputs/sources.json")
    args = parser.parse_args()
    pair = json.loads(args.sources.read_text())
    runner = Path(__file__).with_name("n10_cpu.py")
    base = [sys.executable, str(runner), "--mesh", args.mesh, "--cpus", "4"]
    for key, flag in (("acquisition", "--old-tree"), ("identification", "--new-tree")):
        tree = pair[key]["checkout"]
        revision = subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip()
        if not revision.startswith(pair[key]["revision"]):
            raise ValueError(f"Wrong revision for {tree}")
        base.extend([flag, tree])
    pilot = args.pilot
    flags = []
    for attempt in range(3):
        record = pilot / "attempt_0.npz"
        receipt = json.loads(record.with_suffix(".receipt.json").read_text())
        common = base + ["--record", str(record), "--pilot", str(record.with_suffix(".pilot.json")),
                         "--sha256", receipt["sha256"]]
        root = args.out / f"comparison-{attempt}"
        comparison = root / "compare/comparison.json"
        for mode in ("compare", "declared"):
            command = common + ["--mode", mode, "--out", str(root / mode), *flags]
            if mode == "declared":
                command.extend(["--comparison", str(comparison)])
            subprocess.run(command, check=True)
        preliminary = root / "declared/preliminary.json"
        result = json.loads(preliminary.read_text())
        if result["passed"]:
            for path in [preliminary, comparison]:
                dest = args.out / path.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, dest)
            return
        extension = result["extension"]
        if not extension["required"] or attempt == 2:
            raise RuntimeError(f"Identification failed at {preliminary}")
        flags = ["--" + key.replace("_", "-") for key in ("q_extended", "window_extended") if extension[key]]
        pilot = args.out / f"extension-{attempt}"
        env = dict(os.environ, JAX_PLATFORMS="cuda", JAX_ENABLE_X64="false")
        subprocess.run([os.environ.get("DESIGN_GPU_PYTHON", sys.executable),
                        str(runner.with_name("n10_prelim.py")), "--mesh", args.mesh,
                        "--forward-only", "--duration-s", str(extension["duration_s"]),
                        "--out", str(pilot)], env=env, check=True)


if __name__ == "__main__":
    main()
