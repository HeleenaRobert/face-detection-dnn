import os
import cv2
from utils.dnn_face_utils import load_dnn_model, detect_faces_dnn

def process_image(image_path, output_path, net, show=False):
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not read image: {image_path}")
        return

    faces = detect_faces_dnn(image, net)
    print(f"🟢 {len(faces)} face(s) detected in {os.path.basename(image_path)}")

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)

    if show:
        cv2.imshow(f"Detected: {os.path.basename(image_path)}", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    proto_path = "models/deploy.prototxt"
    model_path = "models/res10_300x300_ssd_iter_140000.caffemodel"
    input_folder = "input"
    output_folder = "output"
    show_preview = True  # set to False if you don’t want image windows popping up

    net = load_dnn_model(proto_path, model_path)

    images = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not images:
        print("❗ No images found in the input folder.")
        return

    for img_file in images:
        input_path = os.path.join(input_folder, img_file)
        output_path = os.path.join(output_folder, f"detected_{img_file}")
        process_image(input_path, output_path, net, show=show_preview)

if __name__ == "__main__":
    main()
