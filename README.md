# RF-DETR Cacao Disease Detection

This repository contains well-commented Python code for training and evaluating an RF-DETR object detection model on a cacao disease dataset exported from Roboflow in COCO format.

The project workflow is:

1. Download cacao object detection dataset from Roboflow as COCO.
2. Verify dataset structure and class labels.
3. Train RF-DETR on the training set.
4. Load the best checkpoint.
5. Evaluate on the test set using COCO mAP, precision, recall, and classification accuracy.
6. Save prediction visualizations for the final project report.

> Important: Do not commit your Roboflow API key to GitHub. Use environment variables or a local `.env` file that is ignored by Git.

---

## Repository structure

```text
rfdetr-cacao-github/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.example.yaml
├── src/
│   ├── download_dataset.py
│   ├── dataset_utils.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── docs/
│   └── report_notes.md
└── results/
    ├── metrics/
    └── predictions/
```

---

## 1. Recommended environment

This project was prepared for Google Colab or a Linux GPU machine.

Recommended GPU:

```text
A100, L4, or T4 GPU
```

Recommended Python:

```text
Python 3.10–3.12
```

Check GPU availability:

```bash
nvidia-smi
```

---

## 2. Installation

### Option A: Google Colab / fresh environment

Run this in a fresh Colab runtime:

```bash
pip install -U "rfdetr[train,loggers]" roboflow supervision pycocotools opencv-python-headless matplotlib pandas numpy pyyaml tqdm
```

### Option B: Local environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Roboflow API setup

Set your Roboflow credentials as environment variables.

### Linux / macOS

```bash
export ROBOFLOW_API_KEY="your_api_key_here"
export ROBOFLOW_WORKSPACE="your_workspace_name"
export ROBOFLOW_PROJECT="your_project_name"
export ROBOFLOW_VERSION="1"
```

### Google Colab

```python
import os
os.environ["ROBOFLOW_API_KEY"] = "your_api_key_here"
os.environ["ROBOFLOW_WORKSPACE"] = "your_workspace_name"
os.environ["ROBOFLOW_PROJECT"] = "your_project_name"
os.environ["ROBOFLOW_VERSION"] = "1"
```

Do not upload your API key to GitHub.

---

## 4. Download dataset from Roboflow

Download the dataset in COCO format:

```bash
python src/download_dataset.py --output-dir data
```

The expected output structure is:

```text
data/cacao-dataset-name/
├── train/
│   ├── _annotations.coco.json
│   └── image files
├── valid/
│   ├── _annotations.coco.json
│   └── image files
└── test/
    ├── _annotations.coco.json
    └── image files
```

Roboflow must have an exported dataset version before downloading.

---

## 5. Train RF-DETR

Update `configs/config.example.yaml`, or pass command-line arguments directly.

### Fast A100 training example

```bash
python src/train.py \
  --dataset-dir data/YOUR_DOWNLOADED_DATASET_FOLDER \
  --output-dir runs/rfdetr_cacao_small \
  --model-size small \
  --epochs 50 \
  --batch-size 16 \
  --grad-accum-steps 1 \
  --lr 1e-4 \
  --device cuda
```

### Safer T4 training example

```bash
python src/train.py \
  --dataset-dir data/YOUR_DOWNLOADED_DATASET_FOLDER \
  --output-dir runs/rfdetr_cacao_small \
  --model-size small \
  --epochs 50 \
  --batch-size 4 \
  --grad-accum-steps 4 \
  --lr 1e-4 \
  --device cuda
```

### Low-memory option

```bash
python src/train.py \
  --dataset-dir data/YOUR_DOWNLOADED_DATASET_FOLDER \
  --output-dir runs/rfdetr_cacao_nano \
  --model-size nano \
  --epochs 30 \
  --batch-size 8 \
  --grad-accum-steps 2 \
  --lr 1e-4 \
  --device cuda
```

---

## 6. Evaluate the trained model

Use the best checkpoint produced by training:

```bash
python src/evaluate.py \
  --dataset-dir data/YOUR_DOWNLOADED_DATASET_FOLDER \
  --checkpoint runs/rfdetr_cacao_small/checkpoint_best_total.pth \
  --model-size small \
  --output-dir results/metrics \
  --device cuda
```

Outputs:

```text
results/metrics/final_metrics.csv
results/metrics/ap_per_class.csv
results/metrics/coco_predictions.json
```

Reported metrics include:

- COCO mAP@0.5:0.95
- COCO mAP@0.5
- COCO mAP@0.75
- Precision at IoU 0.50
- Recall at IoU 0.50
- Classification accuracy for localized detections
- AP@0.5 per class

---

## 7. Save prediction visualizations

```bash
python src/predict.py \
  --dataset-dir data/YOUR_DOWNLOADED_DATASET_FOLDER \
  --checkpoint runs/rfdetr_cacao_small/checkpoint_best_total.pth \
  --model-size small \
  --output-dir results/predictions \
  --num-samples 10 \
  --threshold 0.50
```

Use the saved images in your final PDF report under **Evaluation Results** and **Visualization of Predictions**.

---

## 8. Suggested screenshots for the final project report

Include these in the PDF report:

1. Roboflow dataset version/export page.
2. Dataset structure showing `train`, `valid`, and `test` folders.
3. Sample ground-truth annotation image.
4. Training code cell or terminal command.
5. Training logs showing final validation metrics.
6. Saved checkpoint files.
7. Prediction images with bounding boxes.
8. Final evaluation table and metric graphs.
9. One weak/error example for error analysis.

---

## 9. GitHub upload instructions

```bash
git init
git add .
git commit -m "Initial RF-DETR cacao detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/rfdetr-cacao-detection.git
git push -u origin main
```

---

## 10. Notes

- Export the Roboflow dataset as **COCO** for this workflow.
- Keep `data/`, `runs/`, and model checkpoint files out of GitHub because they are large.
- Keep API keys out of GitHub.
- Use the `checkpoint_best_total.pth` file for final prediction and evaluation.
