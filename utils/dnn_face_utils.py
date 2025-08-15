import cv2
import numpy as np

def load_dnn_model(proto_path, model_path):
    """
    Load the DNN face detection model.
    """
    if not (proto_path and model_path):
        raise ValueError("Model paths must be provided.")
    return cv2.dnn.readNetFromCaffe(proto_path, model_path)

def detect_faces_dnn(image, net, confidence_threshold=0.5):
    """
    Detect faces in an image using the provided DNN model.
    Returns a list of bounding boxes: (x, y, w, h)
    """
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            faces.append((x1, y1, x2 - x1, y2 - y1))

    return faces
