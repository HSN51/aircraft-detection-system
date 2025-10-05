"""evaluate.py
Model değerlendirme ve metrik hesaplama betiği (YOLOv8).

- mAP, precision, recall vb. metriklerin hesaplanması
- Sonuçların JSON/CSV olarak kaydedilmesi
- Türkçe açıklayıcı yorumlar
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from ultralytics import YOLO

from utils import ensure_dir, get_torch_device, save_dict_as_json


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YOLOv8 Değerlendirme Betiği")
    p.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="Model ağırlıkları")
    p.add_argument("--data", type=str, default="data.yaml", help="YOLO data.yaml yolu")
    p.add_argument("--imgsz", type=int, default=640, help="Giriş görüntü boyutu")
    p.add_argument("--conf", type=float, default=0.001, help="Güven eşiği (değerlendirme için düşük tutulur)")
    p.add_argument("--iou", type=float, default=0.6, help="IoU eşiği")
    p.add_argument("--device", type=str, default="auto", help='Cihaz: "auto", "cpu", "0" vs.')
    p.add_argument("--project", type=str, default="runs/val", help="Çıktı proje klasörü")
    p.add_argument("--name", type=str, default="eval", help="Çalışma adı")
    p.add_argument("--exist_ok", action="store_true", help="Mevcut klasörü kullan")
    return p


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    setup_logging()

    device_str = get_torch_device(args.device)
    logging.info(f"Cihaz: {device_str}")

    model = YOLO(args.weights)

    # Değerlendirme
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        iou=args.iou,
        conf=args.conf,
        device=device_str,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        save_json=True,
        verbose=True,
    )

    # Çıktı klasörü
    save_dir = Path(str(results.save_dir))  # type: ignore[attr-defined]
    ensure_dir(save_dir)

    # Metriklerin çıkarılması ve kaydı
    metrics: Dict[str, Any] = {}
    try:
        # Ultralytics v8 metrik alanları
        m = results.metrics  # type: ignore[attr-defined]
        # Object Detection için kutu metrikleri
        metrics.update(
            {
                "box/precision": getattr(m, "precision", None),
                "box/recall": getattr(m, "recall", None),
                "box/mAP50": getattr(m, "map50", None),
                "box/mAP50-95": getattr(m, "map", None),
            }
        )
    except Exception:
        pass

    # Sonuçları JSON olarak yaz
    save_dict_as_json(metrics, str(save_dir / "metrics.json"))

    # Mevcutsa results.csv'yi kopyalamak yerine bir referans bırakıyoruz
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        # Ek olarak son epoch satırını metrics.csv olarak yazabiliriz
        try:
            df = pd.read_csv(results_csv)
            if not df.empty:
                df.tail(1).to_csv(save_dir / "metrics_last_epoch.csv", index=False)
        except Exception:
            pass

    logging.info("Değerlendirme tamamlandı.")


if __name__ == "__main__":
    main()
