"""
Модуль для детекции людей на кадре с использованием YOLOv8.
"""

from ultralytics import YOLO
import cv2


class PersonDetector:
    """
    Класс для детекции людей на изображениях с использованием модели YOLOv8.

    Parameters
    ----------
    weights_path : str
        Путь к файлу весов модели yolov8m.pt.
    conf_threshold : float
        Минимальная уверенность модели для принятия детекции.
    device : str
        Устройство для инференса "cuda".
    imgsz : int
        Размер стороны изображения, к которому масштабируется вход.
    """

    def __init__(
        self,
        weights_path: str = "yolov8m.pt",
        conf_threshold: float = 0.3,
        device: str = "cuda",
        imgsz: int = 960,
    ) -> None:
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.device = device
        self.imgsz = imgsz

    def detect(self, frame):
        """
        Находит людей на кадре.

        Parameters
        ----------
        frame : numpy.ndarray
            Изображение в формате BGR.

        Returns
        -------
        list[dict]
            Список с вхождениями людей, каждый элемент содержит bbox, class_name и confidence.
        """
        results = self.model.predict(
            frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            verbose=False,
        )

        detections = []
        result = results[0]

        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            conf = float(box.conf[0])

            if class_name != "person":
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append(
                {
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "class_name": class_name,
                    "confidence": conf,
                }
            )

        return detections

    @staticmethod
    def draw_detections(frame, detections):
        """
        Отрисовывает детекции на кадре.

        Parameters
        ----------
        frame : numpy.ndarray
            Кадр.
        detections : list[dict]
            Список детекций.

        Returns
        -------
        numpy.ndarray
            Кадр с отрисованными боксами.
        """
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class_name']} {det['confidence']:.2f}"

            # рамка
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # текст чуть выше рамки, чтобы не перекрывать человека
            text_x = x1
            text_y = max(y1 - 5, 15)
            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        return frame
