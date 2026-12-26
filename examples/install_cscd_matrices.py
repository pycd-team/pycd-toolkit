"""Install the three fixed CSCD matrices from the downloaded ZIP archive."""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np


SHAPES = {"Grade3": (8027, 11), "MidMath": (20460, 11), "Math50k": (17944, 9)}
FILENAME = "cscd_embeddings.npz"


def install(archive, data_dir):
    """Validate the whole bundle before writing to the standard dataset paths."""
    matrices = {}
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            dataset = path.parent.name
            if path.name != FILENAME or dataset not in SHAPES or "__MACOSX" in path.parts:
                continue
            if dataset in matrices:
                raise ValueError(f"Duplicate {FILENAME} for {dataset} in {archive}")
            raw = bundle.read(member)
            with np.load(BytesIO(raw), allow_pickle=False) as arrays:
                if "a_matrix" not in arrays:
                    raise ValueError(f"Missing a_matrix in {path}")
                a = arrays["a_matrix"]
                if a.shape != SHAPES[dataset] or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError(f"Expected finite float32 a_matrix of shape {SHAPES[dataset]} in {path}")
            matrices[dataset] = raw

    missing = SHAPES.keys() - matrices.keys()
    if missing:
        raise ValueError(f"Missing {FILENAME} for {', '.join(sorted(missing))} in {archive}")
    files = {Path(data_dir) / name / FILENAME: raw for name, raw in matrices.items()}
    for dest, raw in files.items():
        if dest.exists() and dest.read_bytes() != raw:
            raise FileExistsError(f"Move the existing matrix before installing a different one at {dest}")
    for dest, raw in files.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(raw)
        print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to CSCD_matrices.zip")
    install(parser.parse_args().archive, Path(__file__).resolve().parents[1] / "data")
