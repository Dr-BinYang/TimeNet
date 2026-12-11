import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


RAW_FILE = "weather.csv"
PREPARED_PATH = Path("weather/weather.csv")
ROWS = 52696
VARIABLES = 21
INTERVAL = "10min"


def validate_benchmark(path):
    import numpy as np
    import pandas as pd

    expected_interval = pd.Timedelta(INTERVAL)
    previous_timestamp = None
    row_count = 0
    regular_step_seen = False
    with pd.read_csv(path, chunksize=2048) as chunks:
        for frame in chunks:
            if "date" not in frame or frame.shape[1] != VARIABLES + 1:
                raise ValueError(f"Expected a date column and {VARIABLES} variables.")
            timestamps = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"), format="mixed", errors="raise"))
            if timestamps.hasnans or not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
                raise ValueError("The CSV contains missing dates or non-finite observations.")
            row_count += len(timestamps)
            if len(timestamps) == 0:
                continue
            if previous_timestamp is not None:
                timestamps = timestamps.insert(0, previous_timestamp)
            previous_timestamp = timestamps[-1]
            spacing = timestamps[1:] - timestamps[:-1]
            # Weather has repeated timestamps and gaps on the sampling grid.
            if (spacing < pd.Timedelta(0)).any() or (spacing % expected_interval != pd.Timedelta(0)).any():
                raise ValueError("Weather timestamps must be ordered on the sampling grid.")
            regular_step_seen |= bool((spacing == expected_interval).any())
    if row_count != ROWS:
        raise ValueError(f"Expected {ROWS} rows, got {row_count}.")
    if not regular_step_seen:
        raise ValueError("Weather has no consecutive observations at the expected interval.")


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
    parser = argparse.ArgumentParser(description="Validate and install the weather benchmark for TimeNet.")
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
