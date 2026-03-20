import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "yolo26x.pt"
DEFAULT_WINDOW_NAME = "Box Detection"


def parse_args():
    parser = argparse.ArgumentParser(description="Run realtime YOLO webcam detection.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to a .pt model file")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--window-name", default=DEFAULT_WINDOW_NAME, help="OpenCV window title")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取摄像头画面")
            break

        results = model.predict(frame, conf=args.conf, verbose=False)
        result = results[0]
        annotated_frame = result.plot()
        confidences = result.boxes.conf.tolist() if result.boxes is not None else []
        count = len(confidences)
        best_conf = max(confidences) if confidences else 0.0

        cv2.putText(annotated_frame, "Press q to quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated_frame, f"boxes: {count}  best_conf: {best_conf:.2f}  conf: {args.conf:.2f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(args.window_name, annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
