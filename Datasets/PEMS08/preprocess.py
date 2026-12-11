import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


RAW_FILE = "PEMS08.npz"
PREPARED_PATH = Path("PEMS/PEMS08.npz")
ROWS = 17856
VARIABLES = 170


def validate_benchmark(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        if "data" not in archive.files:
            raise ValueError("Expected a 'data' array in the NPZ file.")
        values = archive["data"]
    if values.ndim != 3 or values.shape[2] == 0:
        raise ValueError("Expected a 'data' array with shape [time, sensor, feature].")
    if values.shape[:2] != (ROWS, VARIABLES):
        raise ValueError(f"Expected {ROWS} time steps and {VARIABLES} sensors, got {values.shape}.")
    if not np.isfinite(values[:, :, 0]).all():
        raise ValueError("The traffic-flow channel contains non-finite observations.")


@contextmanager
def benchmark_stream(source, filename):
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [
                entry for entry in archive.infolist()
                if not entry.is_dir() and PurePosixPath(entry.filename.replace("\\", "/")).name == filename
            ]
            if len(members) != 1:
                raise ValueError(f"Expected one {filename} in {source}, found {len(members)}.")
            with archive.open(members[0]) as stream:
                yield stream
        return
    with source.open("rb") as stream:
        yield stream


def publish_file(staged, destination, replace):
    if replace:
        staged.replace(destination)
    elif os.name == "nt":
        staged.rename(destination)
    else:
        os.link(staged, destination)


def prepare_benchmark(source, destination, replace):
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with benchmark_stream(source, destination.name) as input_stream:
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output_stream:
                staged = Path(output_stream.name)
                copyfileobj(input_stream, output_stream, length=1024 * 1024)
        validate_benchmark(staged)
        publish_file(staged, destination, replace)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main():
    dataset_dir = Path(__file__).resolve().parent
    datasets_dir = dataset_dir.parent
    parser = argparse.ArgumentParser(description="Validate and install the PEMS08 benchmark for TimeNet.")
    parser.add_argument("--source", type=Path, default=dataset_dir / "raw" / RAW_FILE,
                        help="Local benchmark file or ZIP archive")
    parser.add_argument("--output-dir", type=Path, default=datasets_dir,
                        help="Root for prepared files, default is the parent of this dataset's script folder")
    parser.add_argument("--force", action="store_true", help="Replace an existing benchmark after validation")
    args = parser.parse_args()
    destination = args.output_dir / PREPARED_PATH
    try:
        if destination.exists() and not args.force:
            validate_benchmark(destination)
            print(f"Already prepared: {destination}")
            return
        if not args.source.is_file():
            raise FileNotFoundError(f"Run download.py first or provide --source. Missing: {args.source}")
        prepare_benchmark(args.source, destination, args.force)
    except (OSError, ValueError, KeyError, ImportError, BadZipFile, EOFError) as error:
        parser.exit(1, f"Could not prepare {PREPARED_PATH}: {error}\n")
    print(f"Prepared: {destination} ({ROWS} time steps, {VARIABLES} variables)")


if __name__ == "__main__":
    main()
