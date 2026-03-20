from pathlib import Path
import argparse
import sys
import time

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture a small YOLO dataset from a webcam with live preview."
    )
    parser.add_argument(
        "--output",
        default="box_dataset",
        help="Dataset root directory. Default: box_dataset",
    )
    parser.add_argument(
        "--class-name",
        default="box",
        help="Class name used in data.yaml and filenames. Default: box",
    )
    parser.add_argument(
        "--total",
        type=int,
        default=100,
        help="Total images to capture. Default: 100",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=80,
        help="How many images go to train/. Default: 80",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index. Default: 0",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width. Default: 1280",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height. Default: 720",
    )
    return parser.parse_args()


def ensure_dirs(root: Path):
    image_train = root / "images" / "train"
    image_val = root / "images" / "val"
    label_train = root / "labels" / "train"
    label_val = root / "labels" / "val"

    for path in (image_train, image_val, label_train, label_val):
        path.mkdir(parents=True, exist_ok=True)

    return image_train, image_val, label_train, label_val


def write_data_yaml(root: Path, class_name: str):
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        f"  0: {class_name}\n",
        encoding="utf-8",
    )


def draw_overlay(frame, saved_count, total, subset, filename, class_name):
    preview = frame.copy()
    lines = [
        f"class: {class_name}",
        f"progress: {saved_count}/{total}",
        f"current split: {subset}",
        f"next file: {filename}",
        "SPACE: capture",
        "R: reset counter",
        "Q: quit",
    ]

    top = 30
    for line in lines:
        cv2.putText(
            preview,
            line,
            (20, top),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        top += 32

    if saved_count >= total:
        cv2.putText(
            preview,
            "Capture complete. Press Q to exit.",
            (20, top + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    return preview


def main():
    args = parse_args()

    if args.train_count <= 0 or args.total <= 0:
        print("train-count and total must be positive.")
        sys.exit(1)

    if args.train_count >= args.total:
        print("train-count must be smaller than total so val has at least one image.")
        sys.exit(1)

    dataset_root = Path(args.output)
    image_train, image_val, _, _ = ensure_dirs(dataset_root)
    write_data_yaml(dataset_root, args.class_name)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"Failed to open camera index {args.camera}.")
        sys.exit(1)

    saved_count = 0
    last_capture_ts = 0.0
    debounce_seconds = 0.25

    window_name = "Dataset Capture"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        next_index = saved_count + 1
        subset = "train" if saved_count < args.train_count else "val"
        filename = f"{args.class_name}_{next_index:03d}.jpg"

        preview = draw_overlay(
            frame=frame,
            saved_count=saved_count,
            total=args.total,
            subset=subset,
            filename=filename,
            class_name=args.class_name,
        )
        cv2.imshow(window_name, preview)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            saved_count = 0
            print("Counter reset to 0. Existing files were not deleted.")
            time.sleep(0.2)
            continue

        if key == ord(" "):
            now = time.time()
            if now - last_capture_ts < debounce_seconds:
                continue

            if saved_count >= args.total:
                print("Capture target already reached. Press Q to exit.")
                continue

            target_dir = image_train if saved_count < args.train_count else image_val
            target_path = target_dir / filename

            if target_path.exists():
                print(f"Refusing to overwrite existing file: {target_path}")
                continue

            cv2.imwrite(str(target_path), frame)
            saved_count += 1
            last_capture_ts = now
            print(f"Saved [{saved_count}/{args.total}] {target_path}")

    cap.release()
    cv2.destroyAllWindows()

    print("\nDataset root:", dataset_root.resolve())
    print("Images saved to:")
    print("  ", (dataset_root / "images" / "train").resolve())
    print("  ", (dataset_root / "images" / "val").resolve())
    print("Next step: annotate the images, then train with data.yaml.")


if __name__ == "__main__":
    main()
