import os
import sys
import cv2
import time
import numpy as np
import threading
import subprocess
from collections import deque
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request

# Menghubungkan path agar modul core bisa diakses dengan lancar
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from core.utils.mediapipe_helper import MediaPipeHelper

app = Flask(__name__)

# Cache untuk menyimpan model dan label kelas agar tidak di-load berulang kali
models_cache = {}
classes_cache = {}

# Dictionary global untuk memantau status training di background
training_status = {
    "abjad": "idle",
    "kata": "idle",
    "number": "idle"
}

# Inisialisasi MediaPipe Helper secara global untuk digunakan di dalam stream
mp_helper = MediaPipeHelper()

def load_model_and_classes(mode):
    """
    Helper untuk memuat model TensorFlow dan file kelas secara dinamis (Lazy Loading)
    """
    global models_cache, classes_cache
    
    model_path = f"hasil_train/model_{mode}.keras"
    classes_path = f"hasil_train/classes_{mode}.npy"
    
    if mode not in models_cache:
        if os.path.exists(model_path) and os.path.exists(classes_path):
            import tensorflow as tf
            print(f"[INFO] Memuat model dan kelas untuk mode: {mode.upper()}...")
            models_cache[mode] = tf.keras.models.load_model(model_path)
            classes_cache[mode] = np.load(classes_path)
        else:
            return None, None
            
    return models_cache.get(mode), classes_cache.get(mode)

def normalize_live_sequence(sequence_array):
    """
    Fungsi normalisasi translasi berbasis pergelangan tangan (wrist-relative)
    Menyamakan format data live webcam dengan spesifikasi format saat training.
    Input shape: (30, 126)
    """
    normalized = np.copy(sequence_array)
    for f_idx in range(normalized.shape[0]):
        frame_data = normalized[f_idx]
        
        # Tangan Kiri (Indeks 0 - 62)
        if not np.all(frame_data[0:63] == 0):
            wrist_x, wrist_y, wrist_z = frame_data[0], frame_data[1], frame_data[2]
            for i in range(21):
                normalized[f_idx, i * 3] -= wrist_x
                normalized[f_idx, i * 3 + 1] -= wrist_y
                normalized[f_idx, i * 3 + 2] -= wrist_z
                
        # Tangan Kanan (Indeks 63 - 125)
        if not np.all(frame_data[63:126] == 0):
            wrist_x, wrist_y, wrist_z = frame_data[63], frame_data[64], frame_data[65]
            for i in range(21):
                start_idx = 63 + (i * 3)
                normalized[f_idx, start_idx] -= wrist_x
                normalized[f_idx, start_idx + 1] -= wrist_y
                normalized[f_idx, start_idx + 2] -= wrist_z
    return normalized

def run_training_subprocess(mode):
    """
    Fungsi otomatisasi latar belakang menggunakan sys.executable 
    agar dipaksa berjalan di dalam virtual environment yang sama (env_clean).
    """
    global training_status
    training_status[mode] = "training"
    print(f"\n[PIPELINE] Memulai otomatisasi data & training untuk mode: {mode.upper()}")
    
    try:
        # TAHAP 1: Jalankan Dataset Manager menggunakan interpreter env_clean
        print(f"[PIPELINE TAHAP 1] Menjalankan dataset_manager.py untuk mode {mode}...\n")
        manager_process = subprocess.run(
            [sys.executable, "core/utils/dataset_manager.py", "--mode", mode]
        )
        
        if manager_process.returncode != 0:
            training_status[mode] = "failed_manager"
            print(f"[❌ PIPELINE GAGAL] Gagal menggabungkan data. Cek log terminal di atas.")
            return

        # TAHAP 2: Jalankan Training Model menggunakan interpreter env_clean
        print(f"\n[PIPELINE TAHAP 2] Penggabungan sukses! Melanjutkan ke train_model.py...")
        print(f"[INFO] Perhatikan barisan Epoch TensorFlow di bawah ini:\n")
        
        train_process = subprocess.run(
            [sys.executable, "core/training/train_model.py", "--mode", mode, "--epochs", "50"]
        )
        
        if train_process.returncode == 0:
            training_status[mode] = "success"
            
            # Hapus cache model lama agar Flask memuat model baru hasil gabungan
            global models_cache, classes_cache
            if mode in models_cache: del models_cache[mode]
            if mode in classes_cache: del classes_cache[mode]
            print(f"\n[✓ PIPELINE SUKSES] Seluruh proses training {mode.upper()} selesai!")
        else:
            training_status[mode] = "failed_train"
            print(f"\n[❌ PIPELINE GAGAL] Training crash. Cek pesan error TensorFlow di atas.")
            
    except Exception as e:
        training_status[mode] = f"error: {str(e)}"

# =====================================================================
# ROUTING & ENDPOINTS API FLASK
# =====================================================================

@app.route('/')
def index():
    """
    Halaman Utama Web Dashboard
    """
    return render_template('dashboard.html')

@app.route('/collect_page')
def collect_page():
    return render_template('collect.html')

@app.route('/train_page')
def train_page():
    return render_template('train.html', status=training_status)

@app.route('/run_page')
def run_page():
    return render_template('run.html')


def gen_frames_collect(mode, label):
    """
    Generator streaming video khusus untuk fitur mengumpulkan data (Collect)
    Otomatis mengambil sekuensial 30 frame dan merekamnya ke file .npy
    """
    cap = cv2.VideoCapture(0)
    save_dir = os.path.join("dataset", "raw_numpy", mode, label)
    os.makedirs(save_dir, exist_ok=True)
    
    sequence_length = 30
    sequence_data = []
    recording = False
    countdown_start = time.time()
    countdown_duration = 3
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        results = mp_helper.process_frame(frame)
        landmarks = mp_helper.extract_landmarks(results)
        frame = mp_helper.draw_landmarks(frame, results)
        
        now = time.time()
        
        # Logika State: Countdown vs Recording
        if not recording:
            elapsed = now - countdown_start
            if elapsed < countdown_duration:
                remaining = int(countdown_duration - elapsed) + 1
                cv2.putText(frame, f"SIAP-SIAP REKAM!", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"Mulai dalam: {remaining}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                recording = True
                sequence_data = []
        else:
            sequence_data.append(landmarks)
            cv2.putText(frame, "=== SEDANG MEREKAM ===", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {len(sequence_data)}/{sequence_length}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if len(sequence_data) == sequence_length:
                # Simpan Hasil Sekuens NumPy
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                np.save(os.path.join(save_dir, f"sampel_{timestamp}.npy"), np.array(sequence_data))
                # Reset untuk sesi hitung mundur berikutnya
                recording = False
                countdown_start = time.time()
        
        # Konversi frame ke bytes JPEG untuk ditransfer ke halaman web
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                
    cap.release()

@app.route('/video_feed/collect/<mode>/<label>')
def video_feed_collect(mode, label):
    """
    Endpoint Streaming Video untuk Fitur Collect Data
    """
    return Response(gen_frames_collect(mode, label), mimetype='multipart/x-mixed-replace; boundary=frame')


def gen_frames_run(mode):
    """
    Generator streaming video aman untuk Real-time Inference (BiLSTM + Attention)
    Sudah dibuka threshold-nya untuk kebutuhan debugging hasil prediksi.
    """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    frame_queue = deque(maxlen=30)
    predicted_text = "Menginisialisasi..."
    
    # Ambil model dan daftar kelas
    try:
        model, classes = load_model_and_classes(mode)
    except Exception as e:
        print(f"[ERROR LOAD MODEL]: Gagal memuat model/kelas. Detail: {e}")
        model, classes = None, None
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        try:
            # 1. Proses data landmark via MediaPipe
            results = mp_helper.process_frame(frame)
            landmarks = mp_helper.extract_landmarks(results)
            frame = mp_helper.draw_landmarks(frame, results)
            
            # 2. Masukkan ke dalam antrean frame sekuens
            frame_queue.append(landmarks)
            
            # 3. Jalankan prediksi hanya jika frame sudah terkumpul 30
            if len(frame_queue) == 30:
                if model is not None:
                    input_data = np.array(frame_queue)
                    input_data_normalized = normalize_live_sequence(input_data)
                    input_data_final = np.expand_dims(input_data_normalized, axis=0)
                    
                    # Eksekusi prediksi model Deep Learning
                    prediction = model.predict(input_data_final, verbose=0)
                    max_idx = np.argmax(prediction[0])
                    confidence = prediction[0][max_idx]
                    
                    # PERBAIKAN: Langsung tembak hasil prediksi tanpa filter batas 60%
                    predicted_text = f"{classes[max_idx]} ({confidence*100:.1f}%)"
                else:
                    predicted_text = "Model hancur / belum dilatih!"
            else:
                # Mengisi teks tracking loading frame di awal
                predicted_text = f"Mengumpulkan sekuens ({len(frame_queue)}/30)"
                
        except Exception as e:
            # PENTING: Menangkap error utama dan mencetaknya ke Terminal VS Code
            print(f"\n[❌ CRASH PADA FRAME KE-{len(frame_queue)}]: {str(e)}\n")
            predicted_text = "Error Inferensi Tensor!"

        # Render teks dan kotak hitam (Diletakkan di luar try agar selalu muncul di layar)
        cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, f"Hasil: {predicted_text}", (20, h - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                
    cap.release()

@app.route('/video_feed/run/<mode>')
def video_feed_run(mode):
    """
    Endpoint Streaming Video untuk Fitur Real-time Inference Deteksi Isyarat
    """
    return Response(gen_frames_run(mode), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/train/<mode>', methods=['POST'])
def api_train(mode):
    """
    Endpoint API untuk memicu proses training secara Asynchronous via Threading
    """
    global training_status
    if mode not in ["abjad", "kata", "number"]:
        return jsonify({"status": "error", "message": "Mode tidak valid!"}), 400
        
    if training_status[mode] == "training":
        return jsonify({"status": "ignored", "message": f"Model {mode} sedang dalam proses training!"})
        
    # Memulai background thread agar server Flask tidak freeze/hang
    thread = threading.Thread(target=run_training_subprocess, args=(mode,))
    thread.start()
    
    return jsonify({"status": "started", "message": f"Training untuk mode {mode} berhasil dimulai di background."})

@app.route('/api/train_status/<mode>', methods=['GET'])
def api_train_status(mode):
    """
    Endpoint tambahan bagi frontend untuk melakukan polling status proses training
    """
    global training_status
    return jsonify({"mode": mode, "status": training_status.get(mode, "idle")})


if __name__ == '__main__':
    # Pastikan folder esensial sudah terbuat saat server dinyalakan
    os.makedirs("dataset/raw_numpy", exist_ok=True)
    os.makedirs("hasil_train", exist_ok=True)
    
    # Jalankan server Flask lokal di port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)