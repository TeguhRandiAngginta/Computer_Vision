import cv2
import mediapipe as mp
import numpy as np

class MediaPipeHelper:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Inisialisasi modul MediaPipe Hands.
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def process_frame(self, frame):
        """
        Mengubah frame ke RGB dan memprosesnya menggunakan MediaPipe Hands.
        """
        # Konversi warna BGR (OpenCV) ke RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results

    def extract_landmarks(self, results):
        """
        Mengekstrak koordinat (x, y, z) dari tangan kiri dan kanan.
        Total fitur: 126 (63 fitur Tangan Kiri + 63 fitur Tangan Kanan).
        Jika tangan tidak terdeteksi, akan di-padding dengan nilai 0.
        """
        # Inisialisasi array kosong berisi 126 nilai nol
        # Tangan Kiri: indeks 0 - 62 | Tangan Kanan: indeks 63 - 125
        data_landmarks = np.zeros(126)

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Ambil label tangan ('Left' atau 'Right')
                # Catatan: MediaPipe mendeteksi secara flipped (sesuai perspektif selfie/mirror)
                hand_label = handedness.classification[0].label
                
                # Ekstraksi 21 titik landmark (masing-masing x, y, z)
                temp_coords = []
                for lm in hand_landmarks.landmark:
                    temp_coords.extend([lm.x, lm.y, lm.z])
                
                # Masukkan ke dalam indeks array yang sesuai agar posisinya konsisten
                if hand_label == "Left":
                    data_landmarks[0:63] = temp_coords
                elif hand_label == "Right":
                    data_landmarks[63:126] = temp_coords

        return data_landmarks

    def draw_landmarks(self, frame, results):
        """
        Menggambar titik landmark dan garis penghubung tangan pada frame untuk visual feedback.
        """
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        return frame