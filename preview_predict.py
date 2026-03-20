from pathlib import Path
import argparse

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "yolo26x.pt"
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "box_dataset" / "images" / "val"
DEFAULT_WINDOW_NAME = "YOLO Preview"


def parse_args():
    parser = argparse.ArgumentParser(description="Preview YOLO predictions image by image.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to a .pt model file")
    parser.add_argument("--images", default=str(DEFAULT_IMAGE_DIR), help="Directory of input images")
    parser.add_argument("--conf", type=float, default=0.2, help="Confidence threshold")
    parser.add_argument("--window-name", default=DEFAULT_WINDOW_NAME, help="OpenCV window title")
    return parser.parse_args()


def load_images(image_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def render(model: YOLO, image_path: Path, conf: float):
    results = model.predict(str(image_path), verbose=False, conf=conf)
    result = results[0]
    frame = result.plot()
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    confs = boxes.conf.tolist() if boxes is not None else []
    best_conf = max(confs) if confs else 0.0

    cv2.putText(frame, f"{image_path.name}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"boxes: {count}  best_conf: {best_conf:.2f}  conf: {conf:.2f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "a: prev   d: next   q: quit", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()
    image_dir = Path(args.images)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    images = load_images(image_dir)
    if not images:
        raise FileNotFoundError(f"No images found in: {image_dir}")

    model = YOLO(args.model)
    index = 0
    while True:
        frame = render(model, images[index], args.conf)
        cv2.imshow(args.window_name, frame)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            index = min(index + 1, len(images) - 1)
        elif key == ord("a"):
            index = max(index - 1, 0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
