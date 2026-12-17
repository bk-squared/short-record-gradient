"""Run the shared cavity reference calculation."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "table1/recompute_b.py"), run_name="__main__")
