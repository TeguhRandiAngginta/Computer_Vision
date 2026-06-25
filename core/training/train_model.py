import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def build_model(input_shape, num_classes):
    """
    Membangun arsitektur model sesuai spesifikasi:
    BiLSTM + Multi-Head Self-Attention + GlobalAveragePooling + Dropout + Dense Softmax
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_layer")
    
    # 1. Layer Bidirectional LSTM (Menangkap hubungan sekuensial maju-mundur)
    # return_sequences=True wajib aktif agar outputnya berdimensi 3D dan bisa dibaca layer Attention
    bi_lstm = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=True), 
        name="bilstm_layer"
    )(inputs)
    
    # 2. Multi-Head Self-Attention Layer (Fokus pada koordinat/frame yang paling krusial)
    # Self-attention menggunakan tensor bi_lstm sebagai Query, Key, dan Value sekaligus
    attention = tf.keras.layers.MultiHeadAttention(
        num_heads=4, 
        key_dim=64, 
        name="self_attention_layer"
    )(bi_lstm, bi_lstm)
    
    # 3. Pooling & Regularization Layer
    pooling = tf.keras.layers.GlobalAveragePooling1D(name="global_pooling_layer")(attention)
    dropout = tf.keras.layers.Dropout(0.3, name="dropout_layer")(pooling)
    
    # 4. Output Layer (Klasifikasi Multikelas)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name="output_layer")(dropout)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="BiLSTM_Attention_SignLanguage")
    return model

def main():
    # 1. Setup Argument Parser
    parser = argparse.ArgumentParser(description="Skrip Training Model Deep Learning Bahasa Isyarat")
    parser.add_argument("--mode", type=str, required=True, choices=["abjad", "kata", "number"],
                        help="Pilih dataset mode yang ingin dilatih: abjad, kata, atau number")
    parser.add_argument("--epochs", type=int, default=100, help="Jumlah maksimal epoch pelatihan")
    parser.add_argument("--batch_size", type=int, default=32, help="Ukuran batch training")
    args = parser.parse_args()

    mode = args.mode
    dataset_dir = "dataset"
    output_dir = "hasil_train"
    os.makedirs(output_dir, exist_ok=True)

    # 2. Load Dataset Master dari Hasil Dataset Manager
    x_path = os.path.join(dataset_dir, f"X_{mode}.npy")
    y_path = os.path.join(dataset_dir, f"Y_{mode}.npy")

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print(f"[❌ Gagal] Dataset untuk mode '{mode}' tidak ditemukan!")
        print(f"Pastikan Anda sudah menjalankan 'python core/utils/dataset_manager.py --mode {mode}' terlebih dahulu.")
        sys.exit(1)

    X = np.load(x_path)
    Y_strings = np.load(y_path)

    print(f"\n=======================================================")
    print(f" Memulai Proses Training Model Mode: {mode.upper()}")
    print(f" Total Sampel Data : {X.shape[0]}")
    print(f" Dimensi Fitur     : {X.shape[1]} frame x {X.shape[2]} koordinat")
    print(f"=======================================================")

    # 3. Encoding Label Huruf/Kata ke Format Angka & One-Hot
    label_encoder = LabelEncoder()
    Y_encoded = label_encoder.fit_transform(Y_strings)
    num_classes = len(label_encoder.classes_)
    Y_categorical = tf.keras.utils.to_categorical(Y_encoded, num_classes=num_classes)

    # PENTING: Simpan daftar urutan kelas/label agar Flask backend nanti bisa membacanya
    classes_file_path = os.path.join(output_dir, f"classes_{mode}.npy")
    np.save(classes_file_path, label_encoder.classes_)
    print(f"[✓] Berhasil memetakan {num_classes} kelas: {list(label_encoder.classes_)}")
    print(f"    Daftar kelas disimpan ke -> {classes_file_path}")

    # 4. Membagi Dataset (80% Train, 20% Test/Validasi)
    # Menggunakan stratify agar distribusi sampel tiap huruf merata antara train dan test
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y_categorical, test_size=0.2, random_state=42, stratify=Y_encoded
    )

    # 5. Build & Compile Model
    input_shape = (X.shape[1], X.shape[2]) # Outputnya: (30, 126)
    model = build_model(input_shape, num_classes)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    # 6. Konfigurasi Callbacks (EarlyStopping & ModelCheckpoint)
    model_save_path = os.path.join(output_dir, f"model_{mode}.keras")
    
    callbacks = [
        # Berhenti otomatis jika val_loss tidak membaik selama 15 epoch berturut-turut
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=15, 
            restore_best_weights=True,
            verbose=1
        ),
        # Menyimpan berkas model terbaik secara otomatis hanya berdasarkan akurasi validasi tertinggi
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    ]

    # 7. Eksekusi Proses Pelatihan Model (Fit Model)
    print("\n[ Training Diaktifkan... ]")
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    print("\n=======================================================")
    print(f" [✓] Sesi Training Selesai Sukses!")
    print(f" Model Terbaik Disimpan Ke: {model_save_path}")
    print("=======================================================\n")

if __name__ == "__main__":
    main()