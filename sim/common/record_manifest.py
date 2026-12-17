"""Record or verify the native cavity inputs to the band and floor reductions."""
import argparse
import hashlib
from pathlib import Path


def manifest(root):
    for board in ("board_1", "board_2"):
        names = ["plan.json", "bins_hz.txt", "reference.npz"]
        if board == "board_2":
            names.extend(["record_27578.npz", "product_27578.npz"])
        for name in names:
            relative = Path(board) / name
            with (root / relative).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            yield f"{digest}  {relative.as_posix()}\n"


def verify(root):
    if (root / "SHA256SUMS").read_text() != "".join(manifest(root)):
        raise ValueError("Cavity inputs changed since manifest generation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("runs/cavity"))
    root = parser.parse_args().inputs
    (root / "SHA256SUMS").write_text("".join(manifest(root)))
