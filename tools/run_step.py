"""Execute one step of a study, or list its numbered steps, so independent steps can run side by side."""
import argparse
import json

from check_chains import ROOT, check
from run_study import execute


def main():
    studies = json.loads((ROOT / "tools/chains.json").read_text())["studies"]
    check(studies)
    index = {s["id"]: s for s in studies}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=list(index))
    parser.add_argument("step", nargs="?", type=int, help="number in the list this command prints without it")
    args = parser.parse_args()
    steps = index[args.study]["steps"]
    if args.step is None:
        for number, step in enumerate(steps, 1):
            needs = [path for path in step["inputs"] if path.startswith("runs/")]
            after = [str(n) for n, earlier in enumerate(steps[:number - 1], 1)
                     if any(path == out or path.startswith(out + "/") for path in needs for out in earlier["outputs"])]
            other = any(not any(path == out or path.startswith(out + "/") for e in steps for out in e["outputs"]) for path in needs)
            note = ("after steps " + ", ".join(after) if after else "needs no earlier step") + (" and the prerequisite studies" if other else "")
            print(number, step["environment"], step["command"], "|", note)
        return
    if not 1 <= args.step <= len(steps):
        parser.error(f"study {args.study} has steps 1 to {len(steps)}")
    step = steps[args.step - 1]
    print(args.study, step["environment"], step.get("env", {}), step["command"], flush=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    execute(step)


if __name__ == "__main__":
    main()
