import argparse
from http.client import HTTPException
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


SOURCE_URL = "https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS04.npz"
RAW_FILE = "PEMS04.npz"


def validate_download(path, content_length=None):
    size = path.stat().st_size
    if size == 0 or (content_length is not None and size != int(content_length)):
        raise ValueError("Incomplete download.")

    with path.open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError("Expected an NPZ archive.")


def publish_file(staged, destination, replace):
    if replace:
        staged.replace(destination)
    elif os.name == "nt":
        staged.rename(destination)
    else:
        os.link(staged, destination)


def download_file(destination, replace):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(SOURCE_URL, headers={"User-Agent": "TimeNet-dataset-preparation/1.0"})
    staged = None
    try:
        with urlopen(request, timeout=60) as response:
            if response.headers.get_content_type() == "text/html":
                raise ValueError("The server returned a web page instead of the benchmark file.")
            content_length = response.headers.get("Content-Length")
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as stream:
                staged = Path(stream.name)
                copyfileobj(response, stream, length=1024 * 1024)
        validate_download(staged, content_length)
        publish_file(staged, destination, replace)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main():
    dataset_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Download the PEMS04 benchmark file.", epilog=f"Source: {SOURCE_URL}")
    parser.add_argument("--raw-dir", type=Path, default=dataset_dir / "raw",
                        help="Directory for the downloaded file")
    parser.add_argument("--force", action="store_true", help="Replace an existing download after validation")
    args = parser.parse_args()
    destination = args.raw_dir / RAW_FILE
    try:
        if destination.exists() and not args.force:
            validate_download(destination)
            print(f"Already downloaded: {destination}")
            return
        download_file(destination, args.force)
    except (OSError, HTTPException, ValueError) as error:
        parser.exit(1, f"Could not download {SOURCE_URL}\n{error}\n"
                       "Download manually and use preprocess.py --source. Use --force to replace an invalid cache.\n")
    print(f"Downloaded: {destination}")


if __name__ == "__main__":
    main()
