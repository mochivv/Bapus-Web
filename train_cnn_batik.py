# =========================================
# train_cnn_batik.py — versi FIXED
# =========================================
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# --- 1. Load Dataset ---
train_ds = tf.keras.utils.image_dataset_from_directory(
    'dataset_batik/train',
    image_size=(150, 150),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    'dataset_batik/test',
    image_size=(150, 150),
    batch_size=32
)

# ✅ Simpan nama kelas sebelum dataset dimodifikasi
class_names = train_ds.class_names
num_classes = len(class_names)
print("Kelas terdeteksi:", class_names)

# --- 2. Normalisasi ---
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# --- 3. Prefetch untuk optimisasi pipeline ---
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# --- 4. Augmentasi Data ---
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1)
])

# --- 5. Buat Model CNN ---
model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),
    data_augmentation,  # augmentasi saat training

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

# --- 6. Kompilasi Model ---
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# --- 7. Training Model ---
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

# --- 8. Simpan Model ---
os.makedirs('models', exist_ok=True)
model.save('models/model_batik.h5')

print("\n✅ Model tersimpan di: models/model_batik.h5")
print("Kelas yang dilatih:", class_names)

# --- 9. (Opsional) Plot Akurasi & Loss ---
plt.figure(figsize=(8, 4))

# Grafik Akurasi
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Akurasi Training')
plt.plot(history.history['val_accuracy'], label='Akurasi Validasi')
plt.legend()
plt.title('Perbandingan Akurasi')

# Grafik Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Loss Training')
plt.plot(history.history['val_loss'], label='Loss Validasi')
plt.legend()
plt.title('Perbandingan Loss')

plt.tight_layout()
plt.show()
