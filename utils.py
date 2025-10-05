"""utils.py
Yardımcı işlevler: rastgelelik tohumlama, cihaz seçimi, dosya/klasör işlemleri
ve eğitim metriklerini görselleştirme.

Tüm yorumlar eğitim amaçlı Türkçe olarak eklenmiştir.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
import seaborn as sns


# Görsel tema – eğitim çıktılarının tutarlı ve okunabilir olması için
sns.set_theme(style="whitegrid", context="talk")


def seed_everything(seed: int = 42) -> None:
    """Tüm olası kaynaklar için rastgelelik tohumunu ayarlar.

    Bu, sonuçların tekrar üretilebilir olmasını kolaylaştırır.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Bazı deterministik davranışlar performansı etkileyebilir
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_torch_device(preferred: Any = "auto") -> str:
    """PyTorch cihaz seçimini belirler.

    - preferred "auto" ise CUDA mevcutsa ilk GPU ("0"), yoksa "cpu" döner.
    - preferred bir tamsayı ise ilgili GPU indeksini döner (örn. 0, 1).
    - preferred "cpu" veya "cuda" gibi string ise doğrudan döndürür.
    """
    if preferred == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if isinstance(preferred, int):
        return str(preferred)
    if isinstance(preferred, str):
        return preferred
    return "cpu"


def ensure_dir(path: str | os.PathLike[str]) -> None:
    """Klasör yolunun var olduğundan emin olur."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_dict_as_json(data: Mapping[str, Any], out_path: str) -> None:
    """Sözlüğü JSON dosyasına yazar."""
    ensure_dir(Path(out_path).parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def plot_training_curves(results_csv_path: str, out_dir: str) -> None:
    """Ultralytics `results.csv` dosyasından temel metriklere ait grafikler üretir.

    Üretilen grafikler:
    - Kayıp eğrileri (train/val)
    - mAP (50-95), precision, recall
    """
    if not os.path.isfile(results_csv_path):
        return

    ensure_dir(out_dir)
    df = pd.read_csv(results_csv_path)

    # Sütun adları Ultralytics sürümüne göre ufak farklılık gösterebilir.
    # Mümkün olduğunca esnek seçim yapıyoruz.
    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]

    # Kayıp sütunlarını topla
    loss_cols = [c for c in df.columns if "loss" in c]
    metric_map_cols = [
        c for c in df.columns if "mAP50-95" in c or "map50-95" in c or "metrics/mAP50-95" in c
    ]
    precision_cols = [c for c in df.columns if "precision" in c]
    recall_cols = [c for c in df.columns if "recall" in c]

    # Kayıp eğrileri
    if loss_cols:
        plt.figure(figsize=(12, 6))
        for col in loss_cols:
            plt.plot(df[epoch_col], df[col], label=col)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Eğitim Kayıp Eğrileri")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=200)
        plt.close()

    # mAP, Precision, Recall
    plt.figure(figsize=(12, 6))
    plotted_any = False
    if metric_map_cols:
        for col in metric_map_cols:
            plt.plot(df[epoch_col], df[col], label=col)
            plotted_any = True
    if precision_cols:
        for col in precision_cols:
            plt.plot(df[epoch_col], df[col], label=col)
            plotted_any = True
    if recall_cols:
        for col in recall_cols:
            plt.plot(df[epoch_col], df[col], label=col)
            plotted_any = True
    if plotted_any:
        plt.xlabel("Epoch")
        plt.ylabel("Skor")
        plt.title("mAP / Precision / Recall")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "metrics_curves.png"), dpi=200)
        plt.close()
