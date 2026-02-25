"""
ISIC Melanom Veri Seti İndirici
================================
Desteklenen yöntemler (öncelik sırasıyla):
  1. isic-cli   → Resmi ISIC CLI aracı (önerilen)
  2. REST API   → api.isic-archive.com/api/v2 (kayıt gerektirmez)
  3. Kaggle API → kaggle datasets download

Kullanım:
  python download_dataset.py                    # REST API, 2000 melanom + 4000 benign
  python download_dataset.py --method isic-cli
  python download_dataset.py --method kaggle
  python download_dataset.py --melanoma 500 --benign 1500 --workers 8
  python download_dataset.py --method rest --val-split 0.2
"""

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import requests
from PIL import Image
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("download.log")],
)
logger = logging.getLogger(__name__)

# ─── Sabitler ──────────────────────────────────────────────────────────────────
ISIC_API_BASE   = "https://api.isic-archive.com/api/v2"
ISIC_IMG_URL    = "https://isic-archive.com/api/v1/image/{id}/download"  # fallback
OUTPUT_DIR      = Path("data")
IMG_SIZE        = 224          # Son resize boyutu (opsiyonel)
REQUEST_TIMEOUT = 30
RETRY_COUNT     = 3
RETRY_DELAY     = 2.0


# ──────────────────────────────────────────────────────────────────────────────
# Yöntem 1: isic-cli (Resmi Araç — En Hızlı)
# ──────────────────────────────────────────────────────────────────────────────
class IsicCliDownloader:
    """
    pip install isic-cli
    Kayıt gerektirmez. Tüm filtreleme sunucu tarafında yapılır.
    """

    def check_available(self) -> bool:
        return shutil.which("isic") is not None

    def install(self):
        logger.info("isic-cli kuruluyor...")
        subprocess.run([sys.executable, "-m", "pip", "install", "isic-cli", "--quiet"], check=True)

    def download(self, output_dir: Path, melanoma_n: int, benign_n: int, val_split: float):
        if not self.check_available():
            self.install()

        splits = {"train": 1 - val_split, "val": val_split}

        for label, diagnosis_filter, count in [
            ("melanoma", 'diagnosis_1:"Malignant"', melanoma_n),
            ("benign",   'diagnosis_1:"Benign"',    benign_n),
        ]:
            logger.info(f"{label.upper()} indiriliyor... ({count} görüntü)")
            tmp_dir = output_dir / f"_tmp_{label}"
            tmp_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                "isic", "image", "download",
                "--search", diagnosis_filter,
                "--limit", str(count),
                str(tmp_dir),
            ]
            result = subprocess.run(cmd, capture_output=False, text=True)
            if result.returncode != 0:
                logger.error(f"isic-cli hata kodu: {result.returncode}")
                raise RuntimeError("isic-cli indirme başarısız.")

            self._split_and_move(tmp_dir, output_dir, label, val_split)
            shutil.rmtree(tmp_dir, ignore_errors=True)

        _print_summary(output_dir)

    @staticmethod
    def _split_and_move(src: Path, output_dir: Path, label: str, val_split: float):
        images = sorted(src.glob("*.jpg")) + sorted(src.glob("*.jpeg")) + sorted(src.glob("*.png"))
        n_val = int(len(images) * val_split)

        splits = {"val": images[:n_val], "train": images[n_val:]}
        for split, files in splits.items():
            dest = output_dir / split / label
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.move(str(f), dest / f.name)


# ──────────────────────────────────────────────────────────────────────────────
# Yöntem 2: ISIC REST API v2 (Kayıt Gerektirmez)
# ──────────────────────────────────────────────────────────────────────────────
class IsicRestDownloader:
    """
    https://api.isic-archive.com/api/v2/images/
    Sayfalama + paralel indirme destekler.
    """

    def __init__(self, workers: int = 8):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.workers = workers

    def _fetch_image_list(self, diagnosis_1: str, limit: int) -> list[dict]:
        """API'den görüntü meta listesi çek."""
        images, cursor = [], None
        page_size = min(limit, 100)

        pbar = tqdm(total=limit, desc=f"Metadata ({diagnosis_1[:7]})", unit="img")

        while len(images) < limit:
            params = {
                "limit":       page_size,
                "diagnosis_1": diagnosis_1,
                "image_type":  "dermoscopic",
            }
            if cursor:
                params["cursor"] = cursor

            for attempt in range(RETRY_COUNT):
                try:
                    r = self.session.get(
                        f"{ISIC_API_BASE}/images/",
                        params=params,
                        timeout=REQUEST_TIMEOUT,
                    )
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception as e:
                    if attempt == RETRY_COUNT - 1:
                        raise
                    logger.warning(f"Metadata isteği başarısız ({attempt+1}/{RETRY_COUNT}): {e}")
                    time.sleep(RETRY_DELAY)

            batch = data.get("results", [])
            images.extend(batch)
            pbar.update(len(batch))

            next_url = data.get("next")
            if not next_url or not batch:
                break

            # Cursor'u next URL'den çıkar
            try:
                import urllib.parse as up
                cursor = up.parse_qs(up.urlparse(next_url).query).get("cursor", [None])[0]
            except Exception:
                break

        pbar.close()
        return images[:limit]

    def _download_image(self, img_meta: dict, dest: Path) -> Optional[Path]:
        """Tek görüntüyü indir, opsiyonel olarak resize et."""
        isic_id   = img_meta.get("isic_id", img_meta.get("name", "unknown"))
        file_path = dest / f"{isic_id}.jpg"

        if file_path.exists():
            return file_path  # Zaten indirilmiş

        # Resim URL'i API'den gelen files.full ya da doğrudan download endpoint'i
        files = img_meta.get("files", {})
        url   = (files.get("full") or {}).get("url") or \
                f"https://isic-archive.com/api/v1/image/{img_meta.get('_id', isic_id)}/download"

        for attempt in range(RETRY_COUNT):
            try:
                resp = self.session.get(url, timeout=REQUEST_TIMEOUT, stream=True)
                resp.raise_for_status()
                with open(file_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                return file_path
            except Exception as e:
                if attempt == RETRY_COUNT - 1:
                    logger.warning(f"İndirme başarısız [{isic_id}]: {e}")
                    return None
                time.sleep(RETRY_DELAY)

    def download(self, output_dir: Path, melanoma_n: int, benign_n: int, val_split: float):
        label_configs = [
            ("melanoma", "Malignant", melanoma_n),
            ("benign",   "Benign",    benign_n),
        ]

        all_metadata = {}

        for label, diagnosis_1, count in label_configs:
            logger.info(f"\n{'='*50}")
            logger.info(f"{label.upper()} metadata çekiliyor... (hedef: {count})")

            image_list = self._fetch_image_list(diagnosis_1, count)
            logger.info(f"  → {len(image_list)} görüntü bulundu")

            # Train/val bölmesi
            n_val   = int(len(image_list) * val_split)
            splits  = {
                "val":   image_list[:n_val],
                "train": image_list[n_val:],
            }

            for split, items in splits.items():
                dest = output_dir / split / label
                dest.mkdir(parents=True, exist_ok=True)

                logger.info(f"  [{split}] {len(items)} görüntü indiriliyor → {dest}")
                success, fail = 0, 0

                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    futures = {pool.submit(self._download_image, m, dest): m for m in items}
                    with tqdm(total=len(futures), desc=f"{label}/{split}", unit="img") as pbar:
                        for future in as_completed(futures):
                            result = future.result()
                            if result:
                                success += 1
                            else:
                                fail += 1
                            pbar.update(1)

                logger.info(f"  ✓ {success} başarılı, ✗ {fail} başarısız")

            all_metadata[label] = image_list

        # Metadata CSV kaydet
        _save_metadata_csv(all_metadata, output_dir)
        _print_summary(output_dir)


# ──────────────────────────────────────────────────────────────────────────────
# Yöntem 3: Kaggle API
# ──────────────────────────────────────────────────────────────────────────────
class KaggleDownloader:
    """
    Kaggle SIIM-ISIC Melanoma Classification 2020 yarışma verisi.
    ~33K görüntü, histopatoloji onaylı.
    Gereksinim: kaggle.json API anahtarı (~/.kaggle/kaggle.json)
    """

    COMPETITION   = "siim-isic-melanoma-classification"
    DATASET_ALT   = "nodoubttome/skin-cancer9-classesisic"

    def check_available(self) -> bool:
        return shutil.which("kaggle") is not None

    def install(self):
        logger.info("kaggle paketi kuruluyor...")
        subprocess.run([sys.executable, "-m", "pip", "install", "kaggle", "--quiet"], check=True)

    def download(self, output_dir: Path, melanoma_n: int, benign_n: int, val_split: float):
        if not self.check_available():
            self.install()

        kaggle_dir = Path.home() / ".kaggle" / "kaggle.json"
        if not kaggle_dir.exists():
            logger.error(
                "Kaggle API anahtarı bulunamadı!\n"
                "  1. https://www.kaggle.com/settings → API → Create New Token\n"
                f"  2. İndirilen kaggle.json dosyasını {kaggle_dir} konumuna taşıyın\n"
                "  3. chmod 600 ~/.kaggle/kaggle.json"
            )
            sys.exit(1)

        raw_dir = output_dir / "_kaggle_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Kaggle yarışma verisi indiriliyor: {self.COMPETITION}")
        result = subprocess.run([
            "kaggle", "competitions", "download",
            "-c", self.COMPETITION,
            "-p", str(raw_dir),
        ], capture_output=True, text=True)

        if result.returncode != 0:
            logger.warning(f"Yarışma indirme hatası: {result.stderr[:300]}")
            logger.info("Alternatif dataset deneniyor...")
            subprocess.run([
                "kaggle", "datasets", "download",
                "-d", self.DATASET_ALT,
                "-p", str(raw_dir), "--unzip",
            ], check=True)

        # ZIP'leri çıkar
        for zip_file in raw_dir.glob("*.zip"):
            logger.info(f"ZIP çıkarılıyor: {zip_file.name}")
            shutil.unpack_archive(str(zip_file), str(raw_dir))

        # train.csv'den etiket bilgisiyle klasörle
        csv_path = raw_dir / "train.csv"
        if csv_path.exists():
            self._organize_from_csv(csv_path, raw_dir / "train", output_dir, val_split)
        else:
            logger.warning(
                "train.csv bulunamadı. Klasör yapısını manuel düzenlemeniz gerekebilir.\n"
                f"Ham veriler: {raw_dir}"
            )

        _print_summary(output_dir)

    def _organize_from_csv(self, csv_path: Path, img_dir: Path,
                            output_dir: Path, val_split: float):
        """CSV'deki target sütununa göre melanom/benign klasörlerine taşı."""
        logger.info("CSV'ye göre görüntüler organize ediliyor...")

        melanoma_ids, benign_ids = [], []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row.get("image_name", row.get("image_id", ""))
                target = int(row.get("target", row.get("benign_malignant", "0") == "malignant"))
                if target == 1:
                    melanoma_ids.append(img_id)
                else:
                    benign_ids.append(img_id)

        logger.info(f"CSV: {len(melanoma_ids)} melanom, {len(benign_ids)} benign")

        for ids, label in [(melanoma_ids, "melanoma"), (benign_ids, "benign")]:
            n_val = int(len(ids) * val_split)
            for i, img_id in enumerate(ids):
                split = "val" if i < n_val else "train"
                dest  = output_dir / split / label
                dest.mkdir(parents=True, exist_ok=True)

                for ext in [".jpg", ".jpeg", ".png"]:
                    src = img_dir / f"{img_id}{ext}"
                    if src.exists():
                        shutil.copy2(str(src), dest / src.name)
                        break


# ──────────────────────────────────────────────────────────────────────────────
# Ortak Yardımcılar
# ──────────────────────────────────────────────────────────────────────────────
def _save_metadata_csv(metadata: dict[str, list], output_dir: Path):
    """İndirilen görüntülerin metadata'sını CSV olarak kaydet."""
    csv_path = output_dir / "metadata.csv"
    fieldnames = ["isic_id", "label", "diagnosis_1", "diagnosis_3",
                  "age_approx", "sex", "anatom_site_general", "image_type"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for label, images in metadata.items():
            for img in images:
                meta = img.get("metadata", {})
                writer.writerow({
                    "isic_id":            img.get("isic_id", ""),
                    "label":              label,
                    "diagnosis_1":        meta.get("diagnosis_1", ""),
                    "diagnosis_3":        meta.get("diagnosis_3", ""),
                    "age_approx":         meta.get("age_approx", ""),
                    "sex":                meta.get("sex", ""),
                    "anatom_site_general": meta.get("anatom_site_general", ""),
                    "image_type":          meta.get("image_type", "dermoscopic"),
                })

    logger.info(f"Metadata kaydedildi: {csv_path}")


def _print_summary(output_dir: Path):
    """İndirme sonrası klasör istatistiklerini göster."""
    print("\n" + "="*55)
    print("  📊 VERİ SETİ ÖZET")
    print("="*55)

    total = 0
    for split in ["train", "val"]:
        for label in ["melanoma", "benign"]:
            path   = output_dir / split / label
            count  = len(list(path.glob("*.*"))) if path.exists() else 0
            total += count
            print(f"  {split:5s} / {label:8s}: {count:>5,} görüntü  → {path}")

    print(f"\n  Toplam: {total:,} görüntü")
    print(f"  Konum:  {output_dir.resolve()}")
    print("="*55 + "\n")
    print("  ✅ train.py ile eğitim başlatmak için:")
    print(f'     CONFIG["data_dir"] = "{output_dir}"\n')


def verify_dataset(data_dir: Path):
    """Veri setinin bütünlüğünü hızlıca doğrula."""
    print("\n🔍 Veri seti doğrulanıyor...")
    corrupt = []

    for img_path in tqdm(list(data_dir.rglob("*.jpg")) + list(data_dir.rglob("*.png")),
                         desc="Doğrulama"):
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception:
            corrupt.append(img_path)
            img_path.unlink(missing_ok=True)

    if corrupt:
        logger.warning(f"Bozuk görüntüler silindi: {len(corrupt)}")
    else:
        print("  ✓ Tüm görüntüler sağlıklı.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="ISIC Melanom Veri Seti İndirici",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python download_dataset.py                          # REST API, varsayılan ayarlar
  python download_dataset.py --method isic-cli        # Resmi ISIC CLI
  python download_dataset.py --method kaggle          # Kaggle (API key gerekli)
  python download_dataset.py --melanoma 1000 --benign 3000 --workers 16
  python download_dataset.py --verify                 # Sadece mevcut veriyi doğrula
        """,
    )
    parser.add_argument("--method",   choices=["rest", "isic-cli", "kaggle"], default="rest")
    parser.add_argument("--output",   default="data",  help="Çıkış klasörü")
    parser.add_argument("--melanoma", type=int, default=2000, help="Melanom görüntü sayısı")
    parser.add_argument("--benign",   type=int, default=4000, help="Benign görüntü sayısı")
    parser.add_argument("--val-split",type=float, default=0.15, help="Validation oranı (0-1)")
    parser.add_argument("--workers",  type=int, default=8, help="Paralel indirme iş parçacığı")
    parser.add_argument("--verify",   action="store_true", help="İndirme sonrası doğrulama")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Yöntem:  {args.method}")
    logger.info(f"Hedef:   {args.melanoma} melanom + {args.benign} benign")
    logger.info(f"Val:     %{int(args.val_split*100)}")
    logger.info(f"Çıkış:   {output_dir.resolve()}")

    try:
        if args.method == "isic-cli":
            IsicCliDownloader().download(output_dir, args.melanoma, args.benign, args.val_split)

        elif args.method == "kaggle":
            KaggleDownloader().download(output_dir, args.melanoma, args.benign, args.val_split)

        else:  # rest (varsayılan)
            IsicRestDownloader(workers=args.workers).download(
                output_dir, args.melanoma, args.benign, args.val_split
            )

        if args.verify:
            verify_dataset(output_dir)

    except KeyboardInterrupt:
        logger.info("\nİndirme kullanıcı tarafından durduruldu.")
        _print_summary(output_dir)
        sys.exit(0)
    except Exception as e:
        logger.error(f"Kritik hata: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
