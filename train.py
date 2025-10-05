"""train.py
Gelişmiş YOLOv8 eğitim betiği.

Özellikler:
- YOLOv8n tabanlı transfer öğrenmesi
- Veri artırma: mosaic, flip, scale, HSV ayarlamaları vb.
- Öğrenme oranı zamanlaması (cosine) ve erken durdurma (patience)
- Eğitim sırasında doğrulama
- En iyi model ve metriklerin kaydı
- Eğitim eğrilerinin üretimi (loss, mAP, precision, recall)
- Kapsamlı günlükleme ve ilerleme (tqdm)
- GPU/CPU otomatik tespiti
- Yapılandırma üzerinden özelleştirilebilir hiperparametreler
- Eğitim geçmişini CSV olarak dışa aktarma
- Checkpoint alma (periyodik olarak)

Türkçe açıklayıcı yorumlarla birlikte.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Dict

from ultralytics import YOLO

from config import TrainingConfig
from utils import (
    ensure_dir,
    get_torch_device,
    plot_training_curves,
    save_dict_as_json,
    seed_everything,
)


def build_argparser() -> argparse.ArgumentParser:
    """Komut satırı argümanlarını tanımlar."""
    p = argparse.ArgumentParser(description="YOLOv8 Hava Aracı Tespiti Eğitim Betiği")
    p.add_argument("--data", type=str, default="data.yaml", help="YOLO data.yaml yolu")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="Temel model ağırlıkları")
    p.add_argument("--epochs", type=int, default=100, help="Eğitim epoch sayısı")
    p.add_argument("--batch", type=int, default=16, help="Batch boyutu")
    p.add_argument("--imgsz", type=int, default=640, help="Giriş görüntü boyutu")
    p.add_argument("--workers", type=int, default=8, help="DataLoader işçi sayısı")
    p.add_argument("--device", type=str, default="auto", help='Cihaz: "auto", "cpu", "0" vs.')
    p.add_argument("--project", type=str, default="runs/detect", help="Çıktı proje klasörü")
    p.add_argument("--name", type=str, default="train", help="Çalışma adı")
    p.add_argument("--exist_ok", action="store_true", help="Mevcut klasörü kullan")
    p.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")

    # Optimizasyon ve LR
    p.add_argument("--optimizer", type=str, default="SGD", choices=["SGD", "Adam", "AdamW"], help="Optimizasyon")
    p.add_argument("--lr0", type=float, default=0.01, help="Başlangıç LR")
    p.add_argument("--lrf", type=float, default=0.01, help="Son LR çarpanı")
    p.add_argument("--momentum", type=float, default=0.937, help="Momentum")
    p.add_argument("--weight_decay", type=float, default=0.0005, help="Ağırlık çürümesi")
    p.add_argument("--cos_lr", action="store_true", help="Kosinüs LR zamanlaması")

    # Erken durdurma ve doğrulama
    p.add_argument("--patience", type=int, default=20, help="Erken durdurma sabrı")
    p.add_argument("--no_val", action="store_true", help="Eğitim sırasında doğrulamayı kapat")

    # Augmentation
    p.add_argument("--mosaic", type=float, default=0.5)
    p.add_argument("--degrees", type=float, default=0.0)
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--shear", type=float, default=0.0)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--flipud", type=float, default=0.0)
    p.add_argument("--hsv_h", type=float, default=0.015)
    p.add_argument("--hsv_s", type=float, default=0.7)
    p.add_argument("--hsv_v", type=float, default=0.4)

    # Checkpoint
    p.add_argument("--save_period", type=int, default=10, help="Periyodik checkpoint aralığı")

    return p


def make_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Argümanları `TrainingConfig` nesnesine dönüştürür."""
    return TrainingConfig(
        data=args.data,
        model=args.model,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        optimizer=args.optimizer,  # type: ignore[arg-type]
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        cos_lr=args.cos_lr,
        patience=args.patience,
        val=not args.no_val,
        mosaic=args.mosaic,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        fliplr=args.fliplr,
        flipud=args.flipud,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        save=True,
        save_period=args.save_period,
    )


def setup_logging() -> None:
    """Basit, üretim dostu günlükleme kurar."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    setup_logging()

    # Konfigürasyon oluştur
    cfg = make_config_from_args(args)

    # Rastgelelik tohumu ve cihaz seçimi
    seed_everything(cfg.seed)
    device_str = get_torch_device(cfg.device)

    logging.info("Eğitim başlıyor...")
    logging.info(f"Cihaz: {device_str}")
    logging.info(f"Proje klasörü: {cfg.project} / Çalışma: {cfg.name}")

    # Modeli yükle
    model = YOLO(cfg.model)

    # Ultralytics eğitim argümanları
    ul_args: Dict[str, Any] = cfg.to_ultralytics_args()
    ul_args.update({"device": device_str})

    # Eğitim
    results = model.train(**ul_args)

    # Kaydetme dizini (Ultralytics döndürür)
    save_dir = Path(str(results.save_dir))  # type: ignore[attr-defined]

    # Konfigürasyon ve özet bilgisini kaydet
    save_dict_as_json(cfg.as_dict(), str(save_dir / "training_config.json"))

    # Eğitim geçmişini CSV olarak dışa aktarma – Ultralytics zaten results.csv üretir
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        logging.info("Eğitim sonuç grafikleri üretiliyor...")
        plots_out = save_dir / "plots"
        plot_training_curves(str(results_csv), str(plots_out))

    # En iyi ağırlık bilgisi
    best_weights = save_dir / "weights" / "best.pt"
    if best_weights.exists():
        logging.info(f"En iyi model kaydedildi: {best_weights}")
    else:
        logging.warning("En iyi model ağırlığı bulunamadı!")

    logging.info("Eğitim tamamlandı.")


if __name__ == "__main__":
    main()
