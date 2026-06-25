import os
import sys
import cv2
import time
import numpy as np
import argparse
from datetime import datetime

# Menambahkan root directory ke sys.path agar modul core.utils bisa di-import dengan aman
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.utils.mediapipe_helper import MediaPipeHelper

def main():
    # 1. Konfigurasi Argument Parser untuk Terminal
    parser = argparse.ArgumentParser(description="Skrip Pengumpul Dataset Bahasa Isyarat (Numpy)")
    parser.add_argument("--mode", type=str, required=True, choices=["abjad", "kata", "number"], 
                        help="Kategori isyarat: abjad, kata, atau number")
    parser.add_argument("--label", type=str, required=True, 
                        help="Nama gerakan/huruf/angka (contoh: A, gajah, 1)")
    parser.add_argument("--total_samples", type=int, default=10, 
                        help="Jumlah total sampel sekuens yang ingin direkam dalam sesi ini")
    
    args = parser.parse_args()

    # 2. Setup Folder Penyimpanan
    dir_path = os.path.join("dataset", "raw_numpy", args.mode, args.label)
    os.makedirs(dir_path, exist_ok=True)

    # 3. Inisialisasi Kamera dan MediaPipe Helper
    cap = cv2.VideoCapture(0)
    mp_helper = MediaPipeHelper()

    # Parameter Sekuensial
    sequence_length = 30 # Berdasarkan spesifikasi arsitektur BiLSTM (30 frame per sampel)
    
    print(f"\n=======================================================")
    print(f" Memulai Sesi Pengumpulan Data")
    print(f" Kategori : {args.mode.upper()}")
    print(f" Label    : {args.label.upper()}")
    print(f" Target   : {args.total_samples} Sampel Sekuens")
    print(f" Folder   : {dir_path}")
    print(f"=======================================================\n")
    print("Petunjuk: Arahkan kamera ke tangan Anda. Tekan 'q' di jendela kamera untuk keluar.")
    time.sleep(2)

    # Loop utama untuk mengambil setiap sampel sekuens
    for sample_idx in range(1, args.total_samples + 1):
        sequence_data = []
        
        # --- PHASE 1: JEDA & HITUNG MUNDUR (COUNTDOWN) ---
        # Memberikan waktu istirahat dan persiapan bagi user sebelum perekaman dimulai
        countdown_seconds = 3
        start_time = time.time()
        
        while time.time() - start_time < countdown_seconds:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1) # Mirror effect agar posisi tangan natural
            elapsed = time.time() - start_time
            remaining_time = int(countdown_seconds - elapsed) + 1
            
            # Tampilkan informasi hitung mundur di layar
            cv2.putText(frame, f"SIAP-SIAP SAMPEL REKAMAN Ke-{sample_idx}", (30, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Mulai dalam: {remaining_time}", (30, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
            
            cv2.imshow("Pengumpul Data Bahasa Isyarat", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Sesi pengumpulan data dibatalkan oleh pengguna.")
                cap.release()
                cv2.destroyAllWindows()
                sys.exit()

        # --- PHASE 2: PEREKAMAN DATA (30 FRAME CONSECUTIVE) ---
        print(f"-> Merekam sampel ke-{sample_idx}/{args.total_samples}...")
        
        frame_counter = 0
        while frame_counter < sequence_length:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1)
            
            # Ekstraksi Landmark menggunakan Helper
            results = mp_helper.process_frame(frame)
            landmarks = mp_helper.extract_landmarks(results)
            
            # Simpan koordinat frame saat ini ke list sekuens
            sequence_data.append(landmarks)
            frame_counter += 1
            
            # Gambar landmark di layar sebagai umpan balik visual
            frame = mp_helper.draw_landmarks(frame, results)
            
            # Tampilkan status perekaman aktif di layar
            cv2.putText(frame, f"=== SEDANG MEREKAM ===", (30, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Progress Frame: {frame_counter}/{sequence_length}", (30, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            cv2.imshow("Pengumpul Data Bahasa Isyarat", frame)
            cv2.waitKey(1)

        # --- PHASE 3: MENYIMPAN HASIL SEKUENS KE .NPY ---
        sequence_array = np.array(sequence_data) # Mengubah menjadi numpy array shape (30, 126)
        
        # Membuat nama file unik berdasarkan timestamp yang presisi
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        file_name = f"sampel_{timestamp}.npy"
        file_output_path = os.path.join(dir_path, file_name)
        
        # Simpan file matriks
        np.save(file_output_path, sequence_array)
        print(f"   Berhasil disimpan! Shape: {sequence_array.shape} -> {file_name}")
        
    print("\n=======================================================")
    print(" Sesi Pengumpulan Data Selesai Sukses!")
    print("=======================================================")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()