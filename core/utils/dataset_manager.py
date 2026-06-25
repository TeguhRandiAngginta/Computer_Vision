import os
import csv
import numpy as np
import argparse

class DatasetManager:
    def __init__(self, base_dir="dataset"):
        self.base_dir = base_dir
        self.raw_dir = os.path.join(base_dir, "raw_numpy")
        self.csv_dir = os.path.join(base_dir, "processed_csv")
        
        # Buat folder output CSV jika belum ada
        os.makedirs(self.csv_dir, exist_ok=True)

    def normalize_sequence(self, sequence):
        """
        Melakukan normalisasi koordinat (x, y, z) relatif terhadap pergelangan tangan (wrist).
        Mencegah sensitivitas model terhadap jarak/posisi user di depan kamera.
        
        Input shape: (30, 126)
        """
        normalized_sequence = np.copy(sequence)
        
        for frame_idx in range(sequence.shape[0]):
            frame_data = sequence[frame_idx]
            
            # --- 1. TANGAN KIRI (Indeks 0 hingga 62) ---
            left_hand = frame_data[0:63]
            # Jika tangan kiri terdeteksi (tidak bernilai 0 semua)
            if not np.all(left_hand == 0):
                # Landmark 0 adalah Wrist (Pergelangan Tangan)
                wrist_x, wrist_y, wrist_z = left_hand[0], left_hand[1], left_hand[2]
                for lm_idx in range(21):
                    normalized_sequence[frame_idx, lm_idx * 3] -= wrist_x      # x
                    normalized_sequence[frame_idx, lm_idx * 3 + 1] -= wrist_y  # y
                    normalized_sequence[frame_idx, lm_idx * 3 + 2] -= wrist_z  # z
            
            # --- 2. TANGAN KANAN (Indeks 63 hingga 125) ---
            right_hand = frame_data[63:126]
            # Jika tangan kanan terdeteksi (tidak bernilai 0 semua)
            if not np.all(right_hand == 0):
                # Landmark 0 untuk tangan kanan ada di awal blok indeks ke-63
                wrist_x, wrist_y, wrist_z = right_hand[0], right_hand[1], right_hand[2]
                for lm_idx in range(21):
                    start_idx = 63 + (lm_idx * 3)
                    normalized_sequence[frame_idx, start_idx] -= wrist_x      # x
                    normalized_sequence[frame_idx, start_idx + 1] -= wrist_y  # y
                    normalized_sequence[frame_idx, start_idx + 2] -= wrist_z  # z
                    
        return normalized_sequence

    def process_mode(self, mode):
        """
        Memproses semua file .npy dalam kategori mode tertentu (abjad/kata/number)
        """
        mode_path = os.path.join(self.raw_dir, mode)
        if not os.path.exists(mode_path):
            print(f"[⚠️ Peringatan] Folder raw untuk mode '{mode}' tidak ditemukan di: {mode_path}")
            return

        labels = [d for d in os.listdir(mode_path) if os.path.isdir(os.path.join(mode_path, d))]
        if not labels:
            print(f"[⚠️ Peringatan] Tidak ada folder label di dalam folder mode '{mode}'.")
            return

        print(f"\n=======================================================")
        print(f" Memproses Pipeline Data Mode: {mode.upper()}")
        print(f" Ditemukan {len(labels)} Label: {labels}")
        print(f"=======================================================")

        X_data = []
        Y_labels = []

        # Setup File CSV Evaluasi
        csv_file_path = os.path.join(self.csv_dir, f"dataset_{mode}.csv")
        
        # Generate Header untuk CSV (126 koordinat)
        headers = ['sample_id', 'label', 'frame_index']
        for hand in ['left', 'right']:
            for lm in range(21):
                headers.extend([f'{hand}_lm{lm}_x', f'{hand}_lm{lm}_y', f'{hand}_lm{lm}_z'])

        with open(csv_file_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers) # Tulis header baris pertama

            # Looping ke setiap folder label (Misal: A, B, atau gajah, ular)
            for label in labels:
                label_path = os.path.join(mode_path, label)
                npy_files = [f for f in os.listdir(label_path) if f.endswith('.npy')]
                
                print(f"-> Mengolah label '{label}': mendeteksi {len(npy_files)} file sekuens.")

                for file_name in npy_files:
                    file_full_path = os.path.join(label_path, file_name)
                    
                    # 1. Load data mentah .npy (shape: 30, 126)
                    sequence = np.load(file_full_path)
                    
                    if sequence.shape != (30, 126):
                        print(f"   [❌ Skip] File {file_name} korup/shape tidak sesuai: {sequence.shape}")
                        continue
                    
                    # 2. Jalankan Normalisasi Koordinat Translasi
                    normalized_seq = self.normalize_sequence(sequence)
                    
                    # 3. Masukkan ke list master untuk training
                    X_data.append(normalized_seq)
                    Y_labels.append(label)
                    
                    # 4. Ekspor baris demi baris per frame ke file CSV Dokumentasi
                    sample_id = os.path.splitext(file_name)[0]
                    for frame_idx in range(30):
                        row_data = [sample_id, label, frame_idx] + list(normalized_seq[frame_idx])
                        writer.writerow(row_data)

        # 5. Konversi master data ke numpy array
        X_data = np.array(X_data)
        Y_labels = np.array(Y_labels)

        if len(X_data) == 0:
            print(f"[❌ Gagal] Tidak ada data valid yang berhasil diproses untuk mode '{mode}'.")
            return

        # 6. Simpan Master NumPy File Siap Train ke root folder dataset
        np.save(os.path.join(self.base_dir, f"X_{mode}.npy"), X_data)
        np.save(os.path.join(self.base_dir, f"Y_{mode}.npy"), Y_labels)

        print(f"\n[✓] SELESAI! Hasil pipeline untuk mode [{mode}]:")
        print(f"    - File CSV Ringkasan : {csv_file_path}")
        print(f"    - Master X Array (Data) : {os.path.join(self.base_dir, f'X_{mode}.npy')} (Shape: {X_data.shape})")
        print(f"    - Master Y Array (Label): {os.path.join(self.base_dir, f'Y_{mode}.npy')} (Shape: {Y_labels.shape})")


if __name__ == "__main__":
    # Konfigurasi parameter terminal argumen jika ingin dijalankan manual per mode
    parser = argparse.ArgumentParser(description="Pipeline Otomatisasi Dataset NumPy ke CSV & Master Array")
    parser.add_argument("--mode", type=str, choices=["abjad", "kata", "number", "all"], default="all",
                        help="Mode spesifik yang ingin diproses atau 'all' untuk memproses semuanya sekaligus")
    args = parser.parse_args()

    manager = DatasetManager()
    
    if args.mode == "all":
        for m in ["abjad", "kata", "number"]:
            manager.process_mode(m)
    else:
        manager.process_mode(args.mode)