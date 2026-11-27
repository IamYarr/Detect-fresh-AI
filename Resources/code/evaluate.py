import json
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "Resources" / "results"
RESULTS_JSON = RESULTS_DIR / "inference_results.json"
METRICS_DIR = RESULTS_DIR / "metrics"

CLASSES = ["FRESH", "MINOR_DEFECT", "SPOILED"]


def compute_confusion_matrix(records):
    """Таблица 'истинный класс x предсказанный': строки - правда, столбцы - прогноз."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    n = len(CLASSES)
    matrix = [[0] * n for _ in range(n)]
    for record in records:
        true_idx = idx[record["true_class"]]
        pred_idx = idx[record["predicted_class"]]
        matrix[true_idx][pred_idx] += 1
    return matrix


def compute_class_metrics(matrix):
    """Precision / recall / F1 по каждому классу из матрицы ошибок."""
    n = len(CLASSES)
    per_class = {}
    for i, class_name in enumerate(CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(n)) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[i]),
        }
    return per_class


def draw_confusion_matrix(matrix, save_path):
    """Отрисовка матрицы ошибок в PNG (подписи только ASCII: cv2 не умеет кириллицу)."""
    n = len(CLASSES)
    cell, left_margin, top_margin = 170, 220, 130
    width, height = left_margin + cell * n + 30, top_margin + cell * n + 40
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "Confusion matrix", (20, 40), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "Predicted ->", (left_margin + 60, 70), font, 0.6, (90, 90, 90), 1)
    cv2.putText(img, "Actual v", (30, top_margin + 60), font, 0.6, (90, 90, 90), 1)

    short = ["FRESH", "MINOR_DEF.", "SPOILED"]
    for j, name in enumerate(short):
        x = left_margin + j * cell
        cv2.putText(img, name, (x + 20, top_margin - 15), font, 0.55, (0, 0, 0), 1)
        cv2.line(img, (x, top_margin), (x, top_margin + cell * n), (200, 200, 200), 1)
    for i, name in enumerate(CLASSES):
        y = top_margin + i * cell
        cv2.putText(img, name, (15, y + cell // 2 + 5), font, 0.55, (0, 0, 0), 1)
        cv2.line(img, (left_margin, y), (left_margin + cell * n, y), (200, 200, 200), 1)

    for i in range(n):
        row_total = max(sum(matrix[i]), 1)
        for j in range(n):
            x, y = left_margin + j * cell, top_margin + i * cell
            count = matrix[i][j]
            if count:
                # Чем больше доля в строке, тем темнее зелёный
                shade = int(210 - 140 * count / row_total)
                cv2.rectangle(img, (x, y), (x + cell, y + cell), (shade, 255, shade), cv2.FILLED)
            text = str(count)
            (tw, th), _ = cv2.getTextSize(text, font, 0.9, 2)
            cv2.putText(img, text, (x + (cell - tw) // 2, y + (cell + th) // 2),
                        font, 0.9, (0, 0, 0), 2)

    cv2.imwrite(str(save_path), img)


def run_evaluation():
    if not RESULTS_JSON.exists():
        print(f"Ошибка: не найден {RESULTS_JSON}. Сначала запустите inference.py")
        return

    records = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    matrix = compute_confusion_matrix(records)
    per_class = compute_class_metrics(matrix)

    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    accuracy = correct / total if total else 0.0
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(CLASSES)

    metrics = {
        "n_samples": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "classes": CLASSES,
            "note": "rows = actual class, columns = predicted class",
            "values": matrix,
        },
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_confusion_matrix(matrix, METRICS_DIR / "confusion_matrix.png")

    lines = [
        f"Samples: {total}   Accuracy: {accuracy:.4f}   macro-F1: {macro_f1:.4f}",
        "",
        f"{'class':<14}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>9}",
    ]
    for class_name in CLASSES:
        m = per_class[class_name]
        lines.append(f"{class_name:<14}{m['precision']:>10.4f}{m['recall']:>10.4f}"
                     f"{m['f1']:>10.4f}{m['support']:>9}")
    lines += ["", "Confusion matrix (rows = actual, columns = predicted):"]
    header = " ".join(f"{c:>13}" for c in CLASSES)
    lines.append(" " * 15 + header)
    for class_name, row in zip(CLASSES, matrix):
        lines.append(f"{class_name:<15}" + " ".join(f"{v:>13}" for v in row))
    (METRICS_DIR / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nМетрики сохранены: {METRICS_DIR}")


if __name__ == "__main__":
    run_evaluation()
