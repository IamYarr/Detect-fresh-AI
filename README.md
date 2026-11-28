<img width="2752" height="884" alt="Thumbnail" src="https://github.com/user-attachments/assets/09895d24-e3af-4e17-8f92-75983b010f7a" />

# 🍅 Fruit and Vegetable Freshness Control (Computer Vision)

Prototype of a local machine vision system that classifies the freshness of fruits and vegetables from photos. It returns the predicted class and confidence; if confidence is below a threshold, the item gets a `needs_review` flag for manual inspection.

Built for the "Fruit and Vegetable Freshness" task. Uses MobileNetV3-Small by default; another model can be plugged in. Russian version: `README_RUS.md`.

## 📦 Classification
1. 🍏 `FRESH` — no defects, ready for sale.
2. 🍋 `MINOR_DEFECT` — slight signs of spoilage (small spots, softness); suitable for markdown.
3. 🥔 `SPOILED` — obvious spoilage (mold, rot); not for sale.

## ⚙️ Project Architecture

*   **`prepare_data.py`** — splits the dataset 70/15/15 into `train`/`val`/`test` (stratified by class). Copies photos from `raw_img` under UUID names and records the split and seed in `Resources/split.json`. No class balancing during training.
*   **`dataset.py`** — data loading and augmentations via Albumentations.
*   **`model.py`** — loads pretrained weights (transfer learning) and adapts the classifier to the 3 classes.
*   **`train.py`** — trains for 30 epochs and overwrites the weights when an epoch is the best so far.
*   **`inference.py`** — predicts classes for test photos, renders them and writes `inference_results.json`. If confidence is below the threshold (default 0.65, set with `--threshold`), the record gets `needs_review: true` and the image is labeled `[MANUAL_REVIEW]`.
*   **`evaluate.py`** — computes accuracy, macro-F1, per-class precision/recall/F1 and a confusion matrix from `inference_results.json` into `results/metrics/`.
*   **`threshold_sweep.py`** — calibrates the review threshold on the validation split: for each threshold, how many photos go to a human and how many errors pass automatically. Output: `results/threshold_sweep.json`.
*   **`gui.py`** — experimental AI-generated GUI for running scripts and analyzing photos; optional for stable operation.

## 🚀 Deployment and Data Handling

Python 3.12 is required. Dependencies are in `requirements.txt`; an isolated environment is recommended:

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt   # Windows
```

### 0. Dataset and weights
The author's own dataset: 98 photos (FRESH 33, MINOR_DEFECT 31, SPOILED 34). It is included with the trained weights in `Resources/trial-data/dataset_and_weights.zip`. Unpack the archive into `Resources/`; it contains:
- `raw_img/<class>/` — source photos;
- `models/mobilenetv3_freshness.pth` — trained weights.

You can use your own dataset in the same format (three per-class folders in `raw_img`).

### 1. Dataset preparation
```bash
python Resources/code/prepare_data.py --seed 7
```
Copies photos from `raw_img` to `Resources/img/` (train/val/test); originals stay in place. The same seed gives the same split, saved to `Resources/split.json`.

### 2. Training
```bash
python Resources/code/train.py --seed 7
```
The weights of the best epoch are saved to `Resources/models/mobilenetv3_freshness.pth`.

### 3. Inference and metrics
```bash
python Resources/code/inference.py   # JSON + rendered images
python Resources/code/evaluate.py    # metrics and confusion matrix
```

### 4. GUI (experimental)
```bash
python Resources/code/gui.py
```

## 📊 Results
Saved to `Resources/results/`:
- `images/` — photos with the predicted class and confidence;
- `inference_results.json` — structured output for integration with external systems: `predicted_class` holds the clean class, the review decision is a separate boolean `needs_review`;
- `metrics/` — `metrics.json`, `metrics.txt`, `confusion_matrix.png`.

```json
{
    "file_name": "p_r002.png",
    "true_class": "MINOR_DEFECT",
    "predicted_class": "MINOR_DEFECT",
    "confidence": 0.5497,
    "needs_review": true
}
```

## 📈 Test-set metrics
Test set: 18 photos (6 per class), split seed=7. The model was trained on the same split (`Resources/split.json` matches the weights).

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| FRESH | 1.00 | 0.83 | 0.91 | 6 |
| MINOR_DEFECT | 0.63 | 0.83 | 0.71 | 6 |
| SPOILED | 0.60 | 0.50 | 0.55 | 6 |

Accuracy 0.722, macro-F1 0.723. The main errors sit on the MINOR_DEFECT ↔ SPOILED boundary (3 SPOILED photos classified as MINOR_DEFECT): the line between slight defects and clear spoilage is blurry and remains a hard zone with 98 photos.

## 🎚 Manual-review threshold calibration
Calibrated with `threshold_sweep.py` on the validation split (13 photos).

| threshold | to review | share | auto accuracy | SPOILED past review |
|---|---|---|---|---|
| 0.50 | 1 | 0.08 | 0.83 | 2 |
| 0.55–0.90 | 2–8 | 0.15–0.61 | 0.80–0.91 | 1 |
