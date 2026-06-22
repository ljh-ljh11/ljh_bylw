import argparse
import shutil
import zipfile
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def build_session():
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/126.0 Safari/537.36"
        }
    )
    return session


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    session = build_session()

    print(f"[INFO] Downloading from: {url}")
    with session.get(url, stream=True, timeout=(15, 60), allow_redirects=True) as r:
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB

        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

                    if total > 0:
                        percent = downloaded * 100 / total
                        print(
                            f"\r[Downloading] {percent:6.2f}% "
                            f"({downloaded / 1024 / 1024:.1f}MB / {total / 1024 / 1024:.1f}MB)",
                            end=""
                        )
                    else:
                        print(
                            f"\r[Downloading] {downloaded / 1024 / 1024:.1f}MB",
                            end=""
                        )

    print(f"\n[OK] Download finished: {dst}")


def extract_zip(zip_path: Path, out_dir: Path):
    print(f"[INFO] Extracting: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[OK] Extracted to: {out_dir}")


def reorganize_val_folder(dataset_root: Path):
    val_dir = dataset_root / "val"
    images_dir = val_dir / "images"
    anno_file = val_dir / "val_annotations.txt"

    if not images_dir.exists():
        print("[INFO] val/images not found, maybe already reorganized. Skip.")
        return

    if not anno_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {anno_file}")

    print("[INFO] Reorganizing validation folder...")

    img_to_class = {}
    with open(anno_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                img_name, class_id = parts[0], parts[1]
                img_to_class[img_name] = class_id

    moved = 0
    for img_path in images_dir.iterdir():
        if not img_path.is_file():
            continue

        class_id = img_to_class.get(img_path.name)
        if class_id is None:
            continue

        target_dir = val_dir / class_id / "images"
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(img_path), str(target_dir / img_path.name))
        moved += 1

    try:
        images_dir.rmdir()
    except OSError:
        pass

    print(f"[OK] Validation set reorganized. Moved {moved} images.")


def main():
    parser = argparse.ArgumentParser(description="Download and prepare Tiny-ImageNet-200")
    parser.add_argument("--output-dir", type=str, default="./data")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / "tiny-imagenet-200.zip"
    dataset_root = output_dir / "tiny-imagenet-200"

    if not dataset_root.exists():
        if not zip_path.exists():
            download_file(TINY_IMAGENET_URL, zip_path)
        else:
            print(f"[INFO] Zip already exists: {zip_path}")

        extract_zip(zip_path, output_dir)
    else:
        print(f"[INFO] Dataset already extracted: {dataset_root}")

    reorganize_val_folder(dataset_root)

    if not args.keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"[INFO] Removed zip: {zip_path}")

    print("\n[DONE] Tiny-ImageNet is ready.")
    print(f"[PATH] {dataset_root}")


if __name__ == "__main__":
    main()