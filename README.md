# 🛩️ Aircraft Detection System

Deep learning-based aircraft detection system using **YOLOv8** transfer learning for aerial imagery analysis.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-red.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-8.1.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Performance

Trained on **Aerial Airport Dataset** (Roboflow):
- **mAP50:** 90.1%
- **mAP50-95:** 47.9%
- **Precision:** 86.2% | **Recall:** 84.0%
- **Dataset:** 708 train + 68 validation images

## 📊 Results

<p align="center">
  <img src="demo/metrics_curves.png" width="45%" />
  <img src="demo/loss_curves.png" width="45%" />
</p>

## ✨ Features

- **YOLOv8n** transfer learning with custom fine-tuning
- Data augmentation (mosaic, flip, scale, HSV)
- Learning rate scheduling & early stopping
- Real-time detection (image/video/webcam)
- Comprehensive evaluation metrics
- Turkish educational comments

## 🚀 Quick Start

```bash
# 1. Clone repository
git clone https://github.com/HSN51/aircraft-detection-system.git
cd aircraft-detection-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model
python train.py --data data_new.yaml --epochs 50 --batch 16 --imgsz 640

# 4. Detect objects
python detect.py --weights runs/detect/train/weights/best.pt --source path/to/images

# 5. Webcam demo
python detect.py --weights runs/detect/train/weights/best.pt --source 0
```

## 📁 Project Structure

```
├── config.py          # Training configuration
├── utils.py           # Helper functions
├── train.py           # Training script
├── detect.py          # Detection script
├── evaluate.py        # Evaluation metrics
├── data_new.yaml      # Dataset config
└── requirements.txt   # Dependencies
```

## 📖 Usage

### Training
```bash
python train.py --data data_new.yaml --epochs 50 --batch 16 --device auto
```

### Detection
```bash
# Images/Folder
python detect.py --weights best.pt --source images/

# Webcam
python detect.py --weights best.pt --source 0
```

### Evaluation
```bash
python evaluate.py --weights best.pt --data data_new.yaml
```

## 🛠️ Tech Stack

- **Framework:** Ultralytics YOLOv8
- **Deep Learning:** PyTorch 2.1.2
- **Computer Vision:** OpenCV
- **Visualization:** Matplotlib, Seaborn

## 📊 Dataset

Dataset from [Roboflow Universe - Aerial Airport](https://universe.roboflow.com/gdit/aerial-airport/dataset/1)

Expected YOLO format:
```
dataset/
├── train/images/  # Training images
├── train/labels/  # Training labels (.txt)
├── valid/images/  # Validation images
└── valid/labels/  # Validation labels
```

## 📝 License

MIT License - see [LICENSE](LICENSE) for details

## 👨‍💻 Author

**Hasan** - [GitHub](https://github.com/HSN51)

---

⭐ Star this repo if you find it useful!
