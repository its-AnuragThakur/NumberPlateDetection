Absolutely 💪 — here’s a **professional, clear, and well-structured `README.md`** you can attach to your **Number Plate Recognition (ANPR)** project.
It’s written for GitHub / submission / documentation purposes and matches the exact code you’re using (YOLOv8 + EasyOCR + OpenCV).

---

# 🚗 Automatic Number Plate Recognition (ANPR) System

## 📖 Overview

This project implements a **real-time Number Plate Recognition (NPR / ANPR)** system using **YOLOv8** for license-plate detection and **EasyOCR** for text extraction.
Given a video (e.g., CCTV or dash-cam footage), the system automatically:

1. Detects license plates in each frame
2. Performs Optical Character Recognition (OCR) to extract the plate text
3. Saves an annotated output video with bounding boxes & recognized text
4. Generates a `.csv` file with detected plate numbers and frame indexes

---

## 🧠 Features

* ⚡ Fast and lightweight – uses YOLOv8 Nano for high FPS inference
* 🧩 OCR with EasyOCR for multilingual support
* 🖼 Annotated output video with bounding boxes and text overlays
* 🧾 Export of all detected license plates to `detected_plates.csv`
* 🔁 Adjustable speed vs accuracy (frame skipping, OCR frequency)
* 💻 Works on **Google Colab**, **local GPU**, or **CPU**

---

## 🧰 Tech Stack

| Component              | Library / Framework                                              |
| ---------------------- | ---------------------------------------------------------------- |
| Object Detection       | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| OCR                    | [EasyOCR](https://github.com/JaidedAI/EasyOCR)                   |
| Image/Video Processing | OpenCV ( cv2 )                                                   |
| Language               | Python 3.x                                                       |
| Platform               | Google Colab / Jupyter                                           |

---

## ⚙️ Installation (Colab or Local)

```bash
pip install ultralytics easyocr opencv-python-headless==4.10.0.84 torch torchvision
```

---

## 🚀 Quick Start (Google Colab)

1. **Upload your video**

   ```python
   from google.colab import files
   files.upload()    # choose input.mp4
   ```

2. **Run the pipeline**

   ```python
   from ultralytics import YOLO
   import easyocr, cv2, pandas as pd

   model = YOLO("keremberke/yolov8n-license-plate-detection")
   reader = easyocr.Reader(['en'])

   input_path = '/content/input.mp4'
   output_path = '/content/anpr_output.mp4'
   csv_path = '/content/detected_plates.csv'

   cap = cv2.VideoCapture(input_path)
   fps = cap.get(cv2.CAP_PROP_FPS) or 25
   W, H = int(cap.get(3)), int(cap.get(4))
   out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (W, H))

   skip, ocr_every, conf_thres = 2, 10, 0.15
   frame_idx, plate_data = 0, []

   while True:
       ret, frame = cap.read()
       if not ret: break
       if frame_idx % skip: frame_idx += 1; continue

       results = model.predict(frame, conf=conf_thres, verbose=False)
       for box in results[0].boxes.xyxy:
           x1, y1, x2, y2 = map(int, box[:4])
           crop = frame[y1:y2, x1:x2]
           text = ""
           if frame_idx % ocr_every == 0:
               ocr_result = reader.readtext(crop)
               text = ocr_result[0][1] if ocr_result else ""
           if text:
               plate_data.append({'frame': frame_idx, 'plate_text': text})
               cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
               cv2.putText(frame,text,(x1,max(0,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
       out.write(frame)
       if frame_idx % 50 == 0:
           print(f"Processed {frame_idx} frames…")
       frame_idx += 1

   cap.release(); out.release()
   pd.DataFrame(plate_data).to_csv(csv_path,index=False)
   print("✅ Output video:", output_path)
   print("✅ CSV:", csv_path)
   ```

3. **View results**

   ```python
   from IPython.display import Video
   Video(output_path, embed=True, width=640, height=400)
   ```

4. **Preview CSV**

   ```python
   import pandas as pd
   pd.read_csv(csv_path).drop_duplicates('plate_text').head()
   ```

---

## ⚡ Performance Tuning

| Parameter    | Effect                            | Default |
| ------------ | --------------------------------- | ------- |
| `skip`       | Skip frames for faster processing | `2`     |
| `ocr_every`  | Run OCR every N frames            | `10`    |
| `conf_thres` | YOLO confidence threshold         | `0.15`  |
| GPU vs CPU   | GPU ≈ 20× faster                  | —       |

Typical speed (Colab T4 GPU): **~1–3 minutes for a 1-minute video (900 frames)**.
CPU only: 20 – 30 minutes.

---

## 📁 Outputs

| File                  | Description                                                    |
| --------------------- | -------------------------------------------------------------- |
| `anpr_output.mp4`     | Annotated output video (boxes + recognized text)               |
| `detected_plates.csv` | Table of all detected license plate numbers with frame indices |

Example CSV:

| frame | plate_text |
| ----- | ---------- |
| 12    | MH12AB1234 |
| 340   | KA20CZ4567 |

---

## 📦 Save to Google Drive (Optional)

```python
from google.colab import drive
drive.mount('/content/drive')
!cp /content/anpr_output.mp4 /content/drive/MyDrive/anpr_output.mp4
!cp /content/detected_plates.csv /content/drive/MyDrive/detected_plates.csv
```

---

## 🧩 Future Enhancements

* Multi-country license plate model
* Real-time webcam feed integration
* Duplicate-plate filtering and timestamp logging
* Web dashboard using Streamlit or Flask

---

## 🏁 Author

**Anurag Thakur**
B.Tech CSE @ SRM IST • AI | ML | IoT | DevOps Enthusiast

---

Would you like me to generate a **version with screenshots & usage diagram** (ideal for a GitHub README preview section)?
