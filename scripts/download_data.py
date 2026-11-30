"""Télécharge et vérifie les jeux de données du projet dans ``data/raw/``.

Sources :
- LOL-v2 Real (689 paires train / 100 test) : miroir Hugging Face ``okhater/lolv2-real``
  (licence Apache-2.0), avec l'arborescence ``{Train,Test}/{Input,GT}``.
- ExDark (7 363 images, 12 classes) : liens Google Drive officiels du dépôt
  github.com/cs-chan/Exclusively-Dark-Image-Dataset. Usage académique non commercial seulement
  (DATASET_TERMS.md).

Dépendances : ``pip install huggingface_hub gdown``.
Usage : ``python scripts/download_data.py [--only lol|exdark]``.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOL_REPO = "okhater/lolv2-real"
LOL_DIR = RAW / "LOL-v2" / "Real_captured"
EXDARK_DIR = RAW / "ExDark"
EXDARK_IMAGES_ID = "1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx"
EXDARK_ANNOTATIONS_ID = "1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i"
EXDARK_CLASSLIST_URL = (
    "https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/"
    "master/Groundtruth/imageclasslist.txt"
)
EXPECTED_LOL = {"Train/Input": 689, "Train/GT": 689, "Test/Input": 100, "Test/GT": 100}
EXPECTED_EXDARK_IMAGES = 7363


def _count_files(folder: Path) -> int:
    """Compte les fichiers (récursivement) d'un dossier, ou 0 s'il n'existe pas."""
    return sum(1 for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else 0


def download_lol() -> None:
    """Télécharge LOL-v2 Real depuis Hugging Face et vérifie les effectifs."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=LOL_REPO,
        repo_type="dataset",
        local_dir=LOL_DIR,
        allow_patterns=["Train/*", "Test/*", "LICENSE", "README.md"],
    )
    for rel, expected in EXPECTED_LOL.items():
        found = _count_files(LOL_DIR / rel)
        status = "OK" if found == expected else "INCOMPLET"
        print(f"[{status}] LOL-v2 {rel} : {found}/{expected}")


def _download_and_extract(file_id: str, archive: Path) -> None:
    """Télécharge une archive Google Drive puis l'extrait à côté d'elle."""
    import gdown

    if not archive.exists():
        gdown.download(id=file_id, output=str(archive), quiet=False)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(archive.parent)


def download_exdark() -> None:
    """Télécharge les images, les annotations et la liste des classes d'ExDark."""
    EXDARK_DIR.mkdir(parents=True, exist_ok=True)
    _download_and_extract(EXDARK_ANNOTATIONS_ID, EXDARK_DIR / "ExDark_Annno.zip")
    _download_and_extract(EXDARK_IMAGES_ID, EXDARK_DIR / "ExDark.zip")
    urllib.request.urlretrieve(EXDARK_CLASSLIST_URL, EXDARK_DIR / "imageclasslist.txt")
    images = _count_files(EXDARK_DIR / "ExDark")
    annotations = _count_files(EXDARK_DIR / "ExDark_Annno")
    status = "OK" if images >= EXPECTED_EXDARK_IMAGES else "INCOMPLET"
    print(f"[{status}] ExDark : {images} images, {annotations} annotations")


def main() -> int:
    """Lance les téléchargements demandés."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["lol", "exdark"], default=None)
    parser.add_argument(
        "--remove-archives", action="store_true", help="supprime les .zip après extraction"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.only in (None, "lol"):
        download_lol()
    if args.only in (None, "exdark"):
        download_exdark()
        if args.remove_archives:
            for archive in EXDARK_DIR.glob("*.zip"):
                archive.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
