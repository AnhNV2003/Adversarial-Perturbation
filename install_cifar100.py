"""Download and extract the official CIFAR-100 Python dataset."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path


OFFICIAL_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
ARCHIVE_NAME = "cifar-100-python.tar.gz"
EXTRACTED_DIR_NAME = "cifar-100-python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/mnt/phd/vlm/data"),
        help="Directory to store the downloaded archive and extracted dataset.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download the archive again even if it already exists.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Extract again even if the target directory already exists.",
    )
    return parser.parse_args()


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file_obj:
        while True:
            chunk = file_obj.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_with_progress(url: str, destination: Path) -> None:
    def reporthook(block_count: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_count * block_size, total_size)
        percent = downloaded * 100.0 / total_size
        print(
            f"\rDownloading: {downloaded / (1024 * 1024):.2f}MB / "
            f"{total_size / (1024 * 1024):.2f}MB ({percent:.1f}%)",
            end="",
            flush=True,
        )

    urllib.request.urlretrieve(url, destination, reporthook=reporthook)
    print()


def ensure_archive(data_root: Path, force_download: bool) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / ARCHIVE_NAME

    if archive_path.exists() and not force_download:
        print(f"Found existing archive: {archive_path}")
    else:
        print(f"Downloading official CIFAR-100 from: {OFFICIAL_URL}")
        download_with_progress(OFFICIAL_URL, archive_path)

    archive_md5 = md5sum(archive_path)
    if archive_md5 != OFFICIAL_MD5:
        raise ValueError(
            f"MD5 mismatch for {archive_path}. Expected {OFFICIAL_MD5}, got {archive_md5}"
        )

    print(f"Archive verified with MD5: {archive_md5}")
    return archive_path


def ensure_extracted(archive_path: Path, data_root: Path, force_extract: bool) -> Path:
    extracted_dir = data_root / EXTRACTED_DIR_NAME

    if extracted_dir.exists() and not force_extract:
        print(f"Found existing extracted dataset: {extracted_dir}")
        return extracted_dir

    print(f"Extracting {archive_path} to {data_root}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_root)

    expected_files = ["train", "test", "meta"]
    missing_files = [name for name in expected_files if not (extracted_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Extraction completed but missing expected files: {', '.join(missing_files)}"
        )

    return extracted_dir


def main() -> None:
    args = parse_args()
    archive_path = ensure_archive(args.data_root, args.force_download)
    extracted_dir = ensure_extracted(archive_path, args.data_root, args.force_extract)

    print("CIFAR-100 is ready.")
    print(f"Archive: {archive_path}")
    print(f"Extracted directory: {extracted_dir}")


if __name__ == "__main__":
    main()
