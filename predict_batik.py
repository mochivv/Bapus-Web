# =========================================
# predict_batik.py
# =========================================
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# --- Load model ---
model = tf.keras.models.load_model('models/model_batik.h5')

# --- Daftar kelas (harus sama seperti saat training) ---
class_names = ['Aceh_Pintu_Aceh', 'Bali_Barong', 'Bali_Merak', 'DKI_Ondel_Ondel',
               'Jawa_Barat_Megamendung', 'Jawa_Timur_Pring', 'Kalimantan_Dayak',
               'Lampung_Gajah', 'Madura_Mataketeran', 'Maluku_Pala', 'NTB_Lumbung',
               'Papua_Asmat', 'Papua_Cendrawasih', 'Papua_Tifa', 'Solo_Parang',
               'Sulawesi_Selatan_Lontara', 'Sumatera_Barat_Rumah_Minang',
               'Sumatera_Utara_Boraspati', 'Yogyakarta_Kawung', 'Yogyakarta_Parang']

# --- Load gambar uji ---
img_path = 'contoh_batik.jpg'  # ganti dengan path gambarmu
img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)  # ubah ke batch size 1

# --- Prediksi ---
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions)]

print(f"Prediksi: {predicted_class}")
