"""Check the ordered simulation recipes without importing a solver or reading run products."""
import argparse
import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]


def relative(value):
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid repository path {value!r}")
    return path.as_posix()


def check(studies):
    available = {}
    for study in studies:
        name = study["id"]
        if name in available or not study["steps"]:
            raise ValueError(f"Duplicate or empty study {name}")
        produced = set()
        for prerequisite in study["requires"]:
            if prerequisite not in available:
                raise ValueError(f"{name} requires an earlier study {prerequisite}")
            produced.update(available[prerequisite])
        for index, step in enumerate(study["steps"], 1):
            label = f"{name} step {index}"
            words = shlex.split(step["command"])
            if len(words) < 2 or words[0] != "python" or not words[1].endswith(".py"):
                raise ValueError(f"{label} requires a Python entry script")
            for word in words[1:]:
                script = word.split("=", 1)[-1]
                if script.endswith(".py") and not (ROOT / relative(script)).is_file():
                    raise ValueError(f"{label} missing script {script}")
            for value in step["inputs"]:
                path = relative(value)
                if path not in produced and (path.startswith("runs/") or not (ROOT / path).is_file()):
                    raise ValueError(f"{label} missing input {path}")
            if not step["outputs"]:
                raise ValueError(f"{label} no outputs specified")
            produced.update(relative(value) for value in step["outputs"])
        available[name] = produced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=ROOT / "tools/chains.json")
    args = parser.parse_args()
    studies = json.loads(args.file.read_text())["studies"]
    try:
        check(studies)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(studies)} studies, {sum(len(s['steps']) for s in studies)} steps checked")
    for study in studies:
        if study.get("missing"):
            print(f"Incomplete {study['id']} — {study['missing']}")


if __name__ == "__main__":
    main()
