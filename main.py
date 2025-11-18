"""
Точка входа в программу: обработка видео crowd.mp4,
детекция людей и сохранение результата.
"""

import argparse
import cv2
import torch
from detector import PersonDetector


def process_video(
    input_path: str,
    output_path: str,
    weights: str = "yolov8m.pt",
    conf: float = 0.3,
    device: str = "cuda",
) -> None:
    """
    Обрабатывает видео: детекция людей, отрисовка, сохранение результата.

    Parameters
    ----------
    input_path : str
        Путь к исходному видео.
    output_path : str
        Путь для сохранения обработанного видео.
    weights : str
        Путь к весам модели YOLOv8.
    conf : float
        Порог уверенности детекции.
    device : str
        Устройство для инференса ("cpu" или "cuda").
    """
    if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detector = PersonDetector(
        weights_path=weights,
        conf_threshold=conf,
        device=device,
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        annotated = detector.draw_detections(frame, detections)
        writer.write(annotated)

    cap.release()
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/input/crowd.mp4")
    parser.add_argument("--output", default="data/output/crowd_annotated.mp4")
    parser.add_argument(
        "--weights",
        default="yolov8m.pt",
        help="Путь к весам YOLOv8 (например, yolov8s.pt, yolov8m.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_path=args.output,
        weights=args.weights,
        conf=args.conf,
        device=args.device,
    )


if __name__ == "__main__":
    main()
