<img width="2752" height="884" alt="Thumbnail" src="https://github.com/user-attachments/assets/09895d24-e3af-4e17-8f92-75983b010f7a" />

# 🍅 Fruit and Vegetable Freshness Control (Computer Vision)

Prototype of a local machine vision system for assessing food quality and classifying food products. The system determines the condition of the product in a photograph, returning the predicted class and confidence level. If the confidence is below a specified threshold, the item gets a separate `needs_review` flag for manual inspection.

The project was completed as part of the "Fruit and Vegetable Freshness" task. By default, the MobileNetV3-Small architecture is used, but integration of another model is possible. A Russian version of this README is available: `README_RUS.md`.

## 📦 Classification
The system classifies products into 3 categories:
1. 🍏 `FRESH` — No defects, ready for sale.
2. 🍋 `MINOR_DEFECT` — Slight signs of spoilage (small spots, softness). Suitable for markdown.
3. 🥔 `SPOILED` — Obvious spoilage (mold, rot). Not suitable for sale.

## ⚙️ Project Architecture

*   **`prepare_data.py`**
    Dataset splitting utility. Copies raw photos (originals stay in `raw_img`), assigns them unique UUIDs, and distributes them in a 70/15/15 ratio into the `train`, `val`, and `test` directories, stratified per class. The split contents are recorded in `Resources/split.json` together with the seed used. This is a plain split: class balancing during training (e.g. `WeightedRandomSampler` or class weights) is not implemented.
    ```bash
    python Resources/code/prepare_data.py --seed 42
    ```
*   **`dataset.py`**
    Data loading pipeline. Forms batches and applies augmentations (rotations, brightness adjustment, blurring) using the Albumentations library.
*   **`model.py`**
    Initialization module. Performs base weight loading (Transfer Learning) and adapts the classifier to the target classes.
*   **`train.py`**
    Main training loop. Always runs for the full number of epochs (30). After each epoch the saved weights are overwritten only if the epoch qualifies as the best one: val_loss is not above the record and val_accuracy is not more than 0.1 below it (the tolerance protects a good checkpoint from small fluctuations). Early stopping is not implemented.
    ```bash
    python Resources/code/train.py --seed 42
    ```
*   **`inference.py`**
    Prediction script. Calculates the predicted freshness class of test photos with rendering and generates `inference_results.json`. If confidence < 0.65, the JSON record gets `needs_review: true` and the rendered image is labeled `[MANUAL_REVIEW]`. The 0.65 threshold is chosen manually and has not yet been validated with a threshold sweep.
*   **`evaluate.py`**
    Metric calculation over `inference_results.json`: accuracy, macro-F1, per-class precision/recall/F1 and a confusion matrix. Written to `results/metrics/` (`metrics.json`, `metrics.txt`, `confusion_matrix.png`).
*   **`gui.py` (experimental GUI)**
    A window for launching the scripts, single-image analysis and batch processing. It was generated with an AI agent and is experimental; the project does not require it.

## 🚀 Deployment and Data Handling

Python 3.12 is required (development used 3.12.8). Dependencies are listed in `requirements.txt`; an isolated environment is recommended:

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt   # Windows
```

### 0. Dataset and weights
The dataset is the author's own: 98 photos of fruits and vegetables (FRESH 33, MINOR_DEFECT 31, SPOILED 34). The dataset and the trained weights are included in the repository as a zip archive: `Resources/trial-data/dataset_and_weights.zip`.

Unpack the archive into `Resources/` — it already contains the right structure:
- `raw_img/<class>/` — the source photos (33/31/34);
- `models/mobilenetv3_freshness.pth` — the trained weights.

You can also use your own dataset in the same format (three per-class folders in `raw_img`).

### 1. Dataset Preparation
```bash
python Resources/code/prepare_data.py --seed 42
```
The script **copies** photos from `raw_img` into `Resources/img/` (train/val/test); originals stay in place, so re-running is safe. The same seed reproduces the same split, which makes results comparable across runs and machines. The split contents are saved to `Resources/split.json`.

### 2. Training
```bash
python Resources/code/train.py --seed 42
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
Run the scripts and analyze photos from a window. The GUI was generated with an AI agent and is provided as a convenience for demos; the main workflow is the scripts above.

## 📊 Results
Results are saved in `Resources/results/`:
- `images/` — photos with the rendered predicted class and confidence score;
- `inference_results.json` — a structured result for integration with external systems: `predicted_class` contains the clean class, and the manual-review decision is passed as a separate boolean field `needs_review` (example below);
- `metrics/` — `metrics.json`, `metrics.txt` and `confusion_matrix.png` (accuracy, macro-F1, per-class precision/recall, confusion matrix).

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
The test set is 18 photos (6/6/6 per class), split seed=7. The model was trained on the same split (the seed is fixed; `Resources/split.json` matches the weights).

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| FRESH | 1.00 | 0.83 | 0.91 | 6 |
| MINOR_DEFECT | 0.63 | 0.83 | 0.71 | 6 |
| SPOILED | 0.60 | 0.50 | 0.55 | 6 |

Accuracy 0.722, macro-F1 0.723. The main errors sit on the MINOR_DEFECT ↔ SPOILED boundary (3 SPOILED photos classified as MINOR_DEFECT): the line between "slight defects" and "clear spoilage" is blurry and remains a hard zone at 98 photos.

For reference: with other seeds (42, 1, 123) on the same dataset the result was 0.61–0.67 — at this dataset size the spread between splits is large, so both numbers (0.72 and 0.61) should be read as an indication, not a precise quality estimate. The previously published "18 of 18" figure belongs to a different, non-fixed split.
