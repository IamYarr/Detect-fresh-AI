<img width="2752" height="884" alt="Thumbnail" src="https://github.com/user-attachments/assets/09895d24-e3af-4e17-8f92-75983b010f7a" />

# 🍅 Fruit and Vegetable Freshness Control (Computer Vision)

Prototype of a local machine vision system for assessing food quality and classifying food products. The system determines the condition of the product in a photograph, returning the predicted class and confidence level. If the confidence is below a specified threshold, the `[MANUAL_REVIEW]` mechanism is triggered to transfer the product for manual inspection.

The project was completed as part of the "Fruit and Vegetable Freshness" task. By default, the MobileNetV3-Small architecture is used, but integration of another model is possible.

## 📦 Classification
The system classifies products into 3 categories:
1. 🍏 `FRESH` — No defects, ready for sale.
2. 🍋 `MINOR_DEFECT` — Slight signs of spoilage (small spots, softness). Suitable for markdown.
3. 🥔 `SPOILED` — Obvious spoilage (mold, rot). Not suitable for sale.

## ⚙️ Project Architecture

*   **`prepare_data.py`**
    Utility for balancing the dataset. Takes raw photos, assigns them unique UUIDs, and distributes them in a 70/15/15 ratio into the `train`, `val`, and `test` directories.
*   **`dataset.py`**
    Data loading pipeline. Forms batches and applies augmentations (rotations, brightness adjustment, blurring) using the Albumentations library.
*   **`model.py`**
    Initialization module. Performs base weight loading (Transfer Learning) and adapts the classifier to the target classes.
*   **`train.py`**
    Main training loop. Implements early stopping logic, saving the weights of the best model based on validation results after each epoch.
*   **`inference.py`**
    Prediction script. Calculates the predicted freshness class of test photos with rendering and generates `inference_results.json`. If confidence < 0.65, the item is flagged for `[MANUAL_REVIEW]`.

## 🚀 Deployment and Data Handling

Required dependencies are pinned in `requirements.txt`. It is recommended to perform the installation in an isolated virtual environment (venv, conda, or similar).

### 1. Dataset Preparation
Before starting training, the raw data must be structured:
1. Create the `Resources/raw_img/` directory.
2. Inside, create three folders strictly corresponding to the target classes: `FRESH`, `MINOR_DEFECT`, and `SPOILED`.
3. Place the unstructured photos into the appropriate folders.
4. Run **`prepare_data.py`**

The script will automatically generate the final structure in `Resources/img/` with the necessary dataset splits.

### 2. Training
#### When using the stock model:
Run the training loop **`train.py`**. The weights of the best model will be saved in `Resources/models/mobilenetv3_freshness.pth`.
#### When using a custom model:
Modify the **`model.py`** and **`train.py`** scripts before running.


### 3. Inference
To test the model on the hold-out set and generate results, run **`inference.py`**

## 📊 Results
Results are saved in `Resources/results/`:
- Images with the rendered predicted class and confidence score.
- A structured `inference_results.json` for integration with external systems.
