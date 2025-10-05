"""detect.py
YOLOv8 ile görüntü/klasör ve gerçek zamanlı (webcam) tespit betiği.

Türkçe yorumlarla birlikte eğitim amaçlı örnek.
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

from ultralytics import YOLO

from utils import get_torch_device


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YOLOv8 Tespit Betiği")
    p.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt", help="Model ağırlıkları")
    p.add_argument("--source", type=str, default="0", help="Giriş: dosya/klasör yolu veya webcam indeksi")
    p.add_argument("--imgsz", type=int, default=640, help="Giriş görüntü boyutu")
    p.add_argument("--conf", type=float, default=0.25, help="Güven eşiği")
    p.add_argument("--iou", type=float, default=0.45, help="IoU eşiği")
    p.add_argument("--device", type=str, default="auto", help='Cihaz: "auto", "cpu", "0" vs.')
    p.add_argument("--project", type=str, default="runs/detect", help="Çıktı proje klasörü")
    p.add_argument("--name", type=str, default="predict", help="Çalışma adı")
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

    # Kaynak belirleme: webcam için tamsayı, diğerleri string
    source: Any
    if args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    results = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device_str,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        save=True,
        save_txt=False,
        save_conf=True,
        stream=False,
        show=False,
        verbose=True,
    )

    # Ultralytics, sonuçları belirtilen klasöre kaydeder.
    logging.info("Tespit tamamlandı.")


if __name__ == "__main__":
    main()
