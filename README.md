# 💡 Face Detection with OpenCV DNN

![Banner](banner.png)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-blueviolet?logo=opencv)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Made with Love](https://img.shields.io/badge/Made%20with-%E2%9D%A4-lightpink)
[![By HeleenaRobert](https://img.shields.io/badge/By-HeleenaRobert-purple?logo=github)](https://github.com/HeleenaRobert)

A clean and modular face detection project using OpenCV's DNN module and the ResNet SSD model.  
Includes both **static image processing** and **real-time webcam detection** with bounding box output.

---

## 🔍 Features

- ✅ Face detection in single or batch images
- ✅ Real-time webcam face detection with bounding boxes
- ✅ Clean modular utility functions
- ✅ Uses OpenCV DNN with ResNet SSD

---

## 📁 Folder Structure

```Structure
face-detection-dnn/
│
├── main.py
├── webcam.py
│
├── utils/
│   └── dnn_face_utils.py
│
├── input/                   # Place test images here
│   ├── test.jpg
│   └── test2.jpg
│
├── output/                  # Result images with face boxes
│   ├── detected_test.jpg
│   └── detected_test2.jpg
│
├── models/                  # Download model files here (Already provided)
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
│
├── requirements.txt
├── .gitignore
├── LICENSE
├── banner.png
└── README.md
```

---

## 📥 Required Model Files

Place these inside the `models/` folder:

- `deploy.prototxt`  
  👉 [Download](https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt)

- `res10_300x300_ssd_iter_140000.caffemodel`  
  👉 [Download](https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel)

📌 Note: The required model files are already included in this repository under the models/ folder, so downloading is optional.

---

## 🚀 How to Run

### 🖼 Detect faces in images (batch support)

```bash
python main.py
```

- Place `.jpg`, `.png`, etc. inside the `input/` folder.
- Outputs are saved in the `output/` folder with green rectangles.

### 📹 Real-time webcam detection

```bash
python webcam.py
```

- Live detection with bounding boxes.
- Press `q` to exit webcam view.

---

## 📦 Requirements

Install all required packages using:

```bash
pip install -r requirements.txt
```

---

## 🧼 Notes

- `input/` and `output/` folders are ignored by Git.
- You can adjust the **confidence threshold** in `utils/dnn_face_utils.py`.
- Preprocessing uses:
  - `scale=1.0`
  - `size=(300x300)`
  - `mean=[104, 117, 123]`

---

## 🖼️ Output Sample

![Sample Output](output/detected_test2.jpg)

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Heleena Robert**  
[GitHub](https://github.com/HeleenaRobert)
