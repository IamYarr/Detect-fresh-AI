import shutil
import random
import uuid
import json
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "Resources" / "raw_img"
TARGET_DATA_DIR = BASE_DIR / "Resources" / "img"
SPLIT_FILE = BASE_DIR / "Resources" / "split.json"

CLASSES = ["FRESH", "MINOR_DEFECT", "SPOILED"]
SPLIT_RATIO = {"train": 0.7, "val": 0.15, "test": 0.15}

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_and_move_data(seed: int, move_files: bool, clean: bool):
    if not RAW_DATA_DIR.exists():
        print(f"Folder {RAW_DATA_DIR} does not exist. Creating one...")
        for cls in CLASSES:
            (RAW_DATA_DIR / cls).mkdir(parents=True, exist_ok=True)
        return

    if clean and TARGET_DATA_DIR.exists():
        shutil.rmtree(TARGET_DATA_DIR)
        print(f"Old split removed: {TARGET_DATA_DIR}")

    if TARGET_DATA_DIR.exists() and any(TARGET_DATA_DIR.iterdir()):
        print(f"Folder {TARGET_DATA_DIR} is not empty: it likely holds a previous split.")
        print("Mixing splits is not allowed. Run with --clean to remove the old split first.")
        return

    rng = random.Random(seed)
    split_result = {}

    for class_name in CLASSES:
        class_dir = RAW_DATA_DIR / class_name
        if not class_dir.exists():
            print(f"Warning! {class_dir} folder does not exist!")
            continue

        images = sorted(
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS
        )
        total_images = len(images)

        if total_images == 0:
            print(f"{class_dir} Warning! No images were selected!")
            continue
        if total_images < 10:
            print(f"Warning! Class {class_name} has only {total_images} photos "
                  f"(< 10): the split may be degenerate, continuing anyway.")

        shuffled = list(images)
        rng.shuffle(shuffled)

        train_end = int(total_images * SPLIT_RATIO["train"])
        val_end = train_end + int(total_images * SPLIT_RATIO["val"])

        splits = {
            "train": shuffled[:train_end],
            "val": shuffled[train_end:val_end],
            "test": shuffled[val_end:]
        }

        for split_name, split_images in splits.items():
            dest_dir = TARGET_DATA_DIR / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)

            for img_path in split_images:
                unique_id = uuid.uuid4().hex[:8]
                # Генерация уникального имени для защиты от перезаписи
                new_filename = f"{img_path.stem}_{unique_id}{img_path.suffix}"
                dest_path = dest_dir / new_filename
                if move_files:
                    shutil.move(str(img_path), str(dest_path))
                else:
                    shutil.copy2(str(img_path), str(dest_path))

            split_result.setdefault(class_name, {})["train"] = sorted(p.name for p in splits["train"])
            split_result[class_name]["val"] = sorted(p.name for p in splits["val"])
            split_result[class_name]["test"] = sorted(p.name for p in splits["test"])

        action = "moved" if move_files else "copied"
        print(f"Class {class_name}: {action} {total_images} new photos "
              f"(Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])})")

    SPLIT_FILE.write_text(
        json.dumps({"seed": seed, "splits": split_result}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"Состав выборок зафиксирован: {SPLIT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Разделение датасета на train/val/test")
    parser.add_argument("--seed", type=int, default=42,
                        help="Зерно генератора случайности (фиксирует состав выборок)")
    parser.add_argument("--move", action="store_true",
                        help="Переносить файлы вместо копирования (по умолчанию копируются)")
    parser.add_argument("--clean", action="store_true",
                        help="Удалить старое разделение в Resources/img перед запуском")
    args = parser.parse_args()
    process_and_move_data(seed=args.seed, move_files=args.move, clean=args.clean)
    print("Images processed")
