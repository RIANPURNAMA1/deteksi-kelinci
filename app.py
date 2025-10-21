import os
from flask import Flask, render_template, request
from ultralytics import YOLO
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/hasil'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Fungsi deteksi kelinci dan simpan gambar dengan bounding box
def deteksi_kelinci_dan_simpan(gambar_path, output_path):
    model = YOLO("kelinci.pt")
    results = model.predict(source=gambar_path, conf=0.3, save=False, verbose=False)

    jumlah_kelinci = 0
    for result in results:
        boxes = result.boxes
        names = model.names
        frame = result.orig_img.copy()

        for box in boxes:
            cls = int(box.cls[0])
            label = names[cls]
            if label.lower() == "kelinci":
                jumlah_kelinci += 1

                # Ambil koordinat dan gambar kotaknya
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2)

        # Simpan hasil gambar yang sudah diberi bounding box
        cv2.imwrite(output_path, frame)

    return jumlah_kelinci

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/proses', methods=['POST'])
def proses():
    if 'gambar' not in request.files:
        return "Tidak ada file gambar"

    file = request.files['gambar']
    if file.filename == '':
        return "Nama file kosong"

    if file:
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        output_filename = f"hasil_{filename}"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        file.save(filepath)

        jumlah_kelinci = deteksi_kelinci_dan_simpan(filepath, output_path)

        return render_template('result.html', jumlah=jumlah_kelinci, img_path=f"/static/hasil/{output_filename}")

if __name__ == '__main__':
    app.run(debug=True)
