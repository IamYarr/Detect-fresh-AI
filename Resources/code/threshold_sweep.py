"""Перебор порога уверенности для механизма ручного контроля.

Один раз прогоняет модель по валидационной выборке и показывает,
что происходит при разных порогах: сколько товара уходит на ручной
контроль и сколько ошибок "проскакивает" мимо контроля автоматически.

Результат: results/threshold_sweep.json + таблица в консоли.
Выбранный порог фиксируется в inference.py (--threshold).
"""

import argparse
import json
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from model import build_model
from dataset import val_transform, CLASSES

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "Resources" / "models" / "mobilenetv3_freshness.pth"
VAL_DIR = BASE_DIR / "Resources" / "img" / "val"
RESULTS_DIR = BASE_DIR / "Resources" / "results"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def collect_predictions():
    """Прогон модели по val: уверенности и классы для каждого фото."""
    if not MODEL_PATH.exists():
        print(f"Ошибка: веса не найдены: {MODEL_PATH}")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    records = []
    with torch.no_grad():
        for true_class in CLASSES:
            class_dir = VAL_DIR / true_class
            if not class_dir.exists():
                continue
            for img_path in class_dir.iterdir():
                if not img_path.is_file():
                    continue
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                tensor = val_transform(image=img_rgb)["image"].unsqueeze(0).to(device)
                probs = F.softmax(model(tensor), dim=1)
                confidence, pred_idx = torch.max(probs, 1)
                records.append({
                    "file": img_path.name,
                    "true_class": true_class,
                    "pred_class": CLASSES[pred_idx.item()],
                    "confidence": round(confidence.item(), 4),
                })
    return records


def sweep(records, thresholds):
    """Для каждого порога: доля ручного контроля и качество автопропуска."""
    rows = []
    for t in thresholds:
        auto = [r for r in records if r["confidence"] >= t]
        review = len(records) - len(auto)
        correct_auto = sum(1 for r in auto if r["pred_class"] == r["true_class"])

        # Проскоки: товар, автоматически (без человека) принятый не с тем классом.
        # Худший случай - SPOILED автоматически ушёл как FRESH (на прилавок).
        spoiled_auto_wrong = sum(
            1 for r in auto if r["true_class"] == "SPOILED" and r["pred_class"] != "SPOILED")
        spoiled_to_fresh = sum(
            1 for r in auto if r["true_class"] == "SPOILED" and r["pred_class"] == "FRESH")

        rows.append({
            "threshold": t,
            "review_count": review,
            "review_rate": round(review / len(records), 3) if records else 0.0,
            "auto_count": len(auto),
            "auto_accuracy": round(correct_auto / len(auto), 3) if auto else None,
            "spoiled_auto_wrong": spoiled_auto_wrong,
            "spoiled_to_fresh": spoiled_to_fresh,
        })
    return rows


def run():
    if not VAL_DIR.exists():
        print(f"Ошибка: не найдена валидационная выборка: {VAL_DIR}")
        print("Сначала выполните prepare_data.py и inference.py")
        return

    records = collect_predictions()
    if not records:
        print("Ошибка: на валидации не найдено фото")
        return

    rows = sweep(records, THRESHOLDS)

    header = (f"{'порог':>6} | {'на контроль':>11} | {'доля':>5} | "
              f"{'точность авто':>13} | {'SPOILED мимо':>12} | {'SPOILED->FRESH':>14}")
    lines = [f"Фото на валидации: {len(records)}", "", header, "-" * len(header)]
    for r in rows:
        auto_acc = f"{r['auto_accuracy']:.2f}" if r["auto_accuracy"] is not None else "-"
        lines.append(f"{r['threshold']:>6.2f} | {r['review_count']:>11} | "
                     f"{r['review_rate']:>5.2f} | {auto_acc:>13} | "
                     f"{r['spoiled_auto_wrong']:>12} | {r['spoiled_to_fresh']:>14}")
    print("\n".join(lines))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "n_val_photos": len(records),
        "note": "перебор порога по валидационной выборке; "
                "review - фото уходит человеку, auto - принимается решением модели",
        "rows": rows,
        "raw_predictions": records,
    }
    out_path = RESULTS_DIR / "threshold_sweep.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Перебор порога ручного контроля")
    parser.parse_args()
    run()
