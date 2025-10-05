"""config.py
Eğitim ve tahmin hiperparametreleri için yapılandırma.

Bu modül, YOLOv8 tabanlı hava aracı tespit sistemi için üretim seviyesinde
bir yapılandırma veri modeli sağlar. Değerler, komut satırı argümanları ile
üstüne yazılabilir. Türkçe yorumlar, eğitim amaçlıdır.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Union


@dataclass
class TrainingConfig:
    """YOLOv8 eğitim yapılandırması.

    Notlar:
    - Model olarak YOLOv8n (nano) transfer öğrenmesi yapılır.
    - Veri artırma (augmentation) parametreleri, Ultralytics eğitim API'sine
      birebir aktarılacak şekilde isimlendirilmiştir.
    - Bu konfigürasyon, esnek ve bakımı kolay olacak şekilde dataclass ile
      tanımlanmıştır.
    """

    # Yol ve proje ayarları
    data: str = "data.yaml"  # YOLO formatında veri yapılandırması
    model: str = "yolov8n.pt"  # Transfer öğrenmesi için temel ağırlıklar
    project: str = "runs/detect"  # Ultralytics varsayılan dizin hiyerarşisi
    name: str = "train"  # Çalışma adı
    exist_ok: bool = True  # Mevcut klasörü ezmeye izin ver

    # Eğitim hiperparametreleri
    epochs: int = 100
    batch: int = 16
    imgsz: int = 640
    workers: int = 8
    seed: int = 42
    device: Union[str, int] = "auto"  # "auto", "cpu", "cuda", ya da GPU indeksi

    # Optimizasyon ve LR planlayıcı
    optimizer: Literal["SGD", "Adam", "AdamW"] = "SGD"
    lr0: float = 0.01  # Başlangıç öğrenme oranı
    lrf: float = 0.01  # Son öğrenme oranı çarpanı (cosine/onecycle için)
    momentum: float = 0.937
    weight_decay: float = 0.0005
    cos_lr: bool = True  # Uygunsa kosinüs LR zamanlaması

    # Erken durdurma ve doğrulama
    patience: int = 20  # İyileşme olmazsa erken durdurma sabrı (epoch)
    val: bool = True  # Eğitim sırasında doğrulama

    # Veri artırma (augmentation) – YOLOv8 ile uyumlu isimler
    mosaic: float = 0.5
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    fliplr: float = 0.5
    flipud: float = 0.0
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4

    # Checkpoint ayarları
    save: bool = True
    save_period: int = 10  # Her N epoch'ta bir ek checkpoint

    # Sınıf isimleri bilgilendirme amaçlı (data.yaml belirleyicidir)
    class_names: List[str] = field(
        default_factory=lambda: ["Aircraft", "Helicopter", "Drone"]
    )

    # Tespit için genel eşik önerileri (detect.py'de de kullanışlı)
    conf: float = 0.25
    iou: float = 0.45

    def to_ultralytics_args(self) -> Dict[str, Union[str, int, float, bool]]:
        """Ultralytics YOLO `model.train()` için argüman sözlüğü üretir.

        Dönüş, Ultralytics API'sinin beklediği isimlerle uyumludur.
        """
        args: Dict[str, Union[str, int, float, bool]] = {
            "data": self.data,
            "epochs": self.epochs,
            "batch": self.batch,
            "imgsz": self.imgsz,
            "workers": self.workers,
            "project": self.project,
            "name": self.name,
            "exist_ok": self.exist_ok,
            "optimizer": self.optimizer,
            "lr0": self.lr0,
            "lrf": self.lrf,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "patience": self.patience,
            "val": self.val,
            "mosaic": self.mosaic,
            "degrees": self.degrees,
            "translate": self.translate,
            "scale": self.scale,
            "shear": self.shear,
            "fliplr": self.fliplr,
            "flipud": self.flipud,
            "hsv_h": self.hsv_h,
            "hsv_s": self.hsv_s,
            "hsv_v": self.hsv_v,
            "save": self.save,
            "save_period": self.save_period,
        }

        # Ultralytics bazı sürümlerde cos_lr parametresini destekler
        if self.cos_lr:
            args["cos_lr"] = True

        return args

    def as_dict(self) -> Dict[str, Union[str, int, float, bool, List[str]]]:
        """Konfigürasyonu sözlük olarak döndürür (günlükleme ve kaydetme için)."""
        return asdict(self)
