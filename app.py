from flask import Flask, render_template, request, url_for, jsonify, redirect
import tensorflow as tf
import numpy as np
import os
from werkzeug.utils import secure_filename
import json

# =====================================================
# APP CONFIG
# =====================================================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs("static/user_collection", exist_ok=True)

USER_COLLECTION = "static/user_collection"

USER_META_FILE = "static/user_collection/meta.json"

if not os.path.exists(USER_META_FILE):
    with open(USER_META_FILE, "w") as f:
        json.dump([], f)

# =====================================================
# MODEL & LABEL
# =====================================================
MODEL_PATH = "models/model_batik.h5"
LABEL_PATH = "models/labels.txt"

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

# =====================================================
# DESKRIPSI
# =====================================================
BATIK_INFO = {
    "Aceh_Pintu_Aceh": {
        "nama": "Pintu Aceh",
        "asal": "Aceh",
        "makna": "Melambangkan keteguhan, perlindungan, dan keberanian masyarakat Aceh."
    },
    "Bali_Barong": {
        "nama": "Barong",
        "asal": "Bali",
        "makna": "Simbol pelindung dari kejahatan dan keseimbangan antara baik dan buruk."
    },
    "Bali_Merak": {
        "nama": "Merak Bali",
        "asal": "Bali",
        "makna": "Melambangkan keindahan, keanggunan, dan kemuliaan."
    },
    "DKI_Ondel_Ondel": {
        "nama": "Ondel-Ondel",
        "asal": "DKI Jakarta (Betawi)",
        "makna": "Simbol penjaga keselamatan dan penolak bala."
    },
    "Jawa_Barat_Megamendung": {
        "nama": "Megamendung",
        "asal": "Jawa Barat (Cirebon)",
        "makna": "Melambangkan kesabaran, ketenangan, dan kebijaksanaan."
    },
    "Jawa_Timur_Pring": {
        "nama": "Pring Sedapur",
        "asal": "Jawa Timur",
        "makna": "Simbol keteguhan, kerukunan, dan kemampuan beradaptasi."
    },
    "Kalimantan_Dayak": {
        "nama": "Motif Dayak",
        "asal": "Kalimantan",
        "makna": "Melambangkan spiritualitas, alam, dan hubungan manusia dengan leluhur."
    },
    "Lampung_Gajah": {
        "nama": "Gajah Lampung",
        "asal": "Lampung",
        "makna": "Simbol kekuatan, kebesaran, dan kemakmuran."
    },
    "Madura_Mataketeran": {
        "nama": "Mataketeran",
        "asal": "Madura",
        "makna": "Melambangkan keberanian, ketegasan, dan karakter kuat."
    },
    "Maluku_Pala": {
        "nama": "Pala Maluku",
        "asal": "Maluku",
        "makna": "Simbol kekayaan alam dan sejarah perdagangan rempah."
    },
    "NTB_Lumbung": {
        "nama": "Lumbung",
        "asal": "Nusa Tenggara Barat",
        "makna": "Melambangkan kemakmuran, ketahanan pangan, dan kesejahteraan."
    },
    "Papua_Asmat": {
        "nama": "Ukiran Asmat",
        "asal": "Papua",
        "makna": "Simbol kekuatan leluhur dan identitas budaya."
    },
    "Papua_Cendrawasih": {
        "nama": "Cendrawasih",
        "asal": "Papua",
        "makna": "Melambangkan keindahan, kemuliaan, dan keharmonisan alam."
    },
    "Papua_Tifa": {
        "nama": "Tifa",
        "asal": "Papua",
        "makna": "Simbol persatuan, komunikasi, dan kebudayaan musik Papua."
    },
    "Solo_Parang": {
        "nama": "Parang Solo",
        "asal": "Surakarta (Solo)",
        "makna": "Melambangkan kekuatan, keberanian, dan kesinambungan hidup."
    },
    "Sulawesi_Selatan_Lontara": {
        "nama": "Lontara",
        "asal": "Sulawesi Selatan",
        "makna": "Simbol ilmu pengetahuan, sejarah, dan identitas Bugis-Makassar."
    },
    "Sumatera_Barat_Rumah_Minang": {
        "nama": "Rumah Gadang",
        "asal": "Sumatera Barat",
        "makna": "Melambangkan kehormatan, adat, dan kekerabatan matrilineal."
    },
    "Sumatera_Utara_Boraspati": {
        "nama": "Boraspati",
        "asal": "Sumatera Utara (Batak)",
        "makna": "Simbol perlindungan, kekuatan spiritual, dan keberuntungan."
    },
    "Yogyakarta_Kawung": {
        "nama": "Kawung",
        "asal": "Yogyakarta",
        "makna": "Melambangkan kesucian, keadilan, dan pengendalian diri."
    },
    "Yogyakarta_Parang": {
        "nama": "Parang",
        "asal": "Yogyakarta",
        "makna": "Simbol tekad, perjuangan, dan pantang menyerah."
    }
}


# =====================================================
# PREDICT FUNCTION
# =====================================================
def predict_image(path):
    img = tf.keras.preprocessing.image.load_img(
        path,
        target_size=(150, 150),
        color_mode="rgb"
    )

    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array, verbose=0)
    index = int(np.argmax(preds))
    confidence = float(preds[0][index]) * 100

    label = labels[index]
    info = BATIK_INFO.get(label)

    return info, confidence

# =====================================================
# ROUTES
# =====================================================

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/koleksi")
def koleksi():
    # ===============================
    # DATASET TRAIN (BATIK RESMI)
    # ===============================
    base = "static/dataset_batik/train"
    koleksi_data = {}

    if os.path.exists(base):
        for folder in sorted(os.listdir(base)):
            folder_path = os.path.join(base, folder)
            if os.path.isdir(folder_path):
                images = [
                    url_for("static", filename=f"dataset_batik/train/{folder}/{img}")
                    for img in sorted(os.listdir(folder_path))
                    if img.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
                koleksi_data[folder] = images

    # ===============================
    # KOLEKSI USER (GAMBAR + META)
    # ===============================
    user_meta = []
    if os.path.exists(USER_META_FILE):
        with open(USER_META_FILE, "r") as f:
            user_meta = json.load(f)

    # ===============================
    # RENDER
    # ===============================
    return render_template(
        "koleksi.html",
        koleksi=koleksi_data,     # dataset training (read-only)
        user_meta=user_meta,      # koleksi tambahan user
        BATIK_INFO=BATIK_INFO     # deskripsi batik resmi
    )


@app.route("/klasifikasi_ajax", methods=["POST"])
def klasifikasi_ajax():
    file = request.files.get("file")
    if not file:
        return jsonify({"status": "error"})

    filename = secure_filename(file.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    info, confidence = predict_image(path)
    os.remove(path)

    if not info:
        return jsonify({
            "status": "unknown",
            "confidence": round(confidence, 2)
        })

    return jsonify({
        "status": "success",
        "nama": info["nama"],
        "asal": info["asal"],
        "makna": info["makna"],
        "confidence": round(confidence, 2)
    })


@app.route("/tambah_koleksi")
def tambah_koleksi():
    return render_template("tambah_koleksi.html")

@app.route("/upload_koleksi", methods=["POST"])
def upload_koleksi():
    file = request.files.get("file")
    nama = request.form.get("nama_batik")
    asal = request.form.get("asal")
    makna = request.form.get("makna")

    if not file or not nama or not asal or not makna:
        return redirect("/tambah_koleksi")

    filename = secure_filename(file.filename)
    save_path = os.path.join(USER_COLLECTION, filename)
    file.save(save_path)

    with open(USER_META_FILE, "r") as f:
        data = json.load(f)

    data.append({
        "image": f"user_collection/{filename}",
        "nama": nama,
        "asal": asal,
        "makna": makna
    })

    with open(USER_META_FILE, "w") as f:
        json.dump(data, f, indent=2)

    return redirect("/koleksi")


@app.route("/hapus_koleksi", methods=["POST"])
def hapus_koleksi():
    filename = request.form.get("filename")
    path = os.path.join(USER_COLLECTION, filename)

    if filename and os.path.exists(path):
        os.remove(path)

    return redirect("/koleksi")

@app.route("/kontak")
def kontak():
    return render_template("kontak.html")

# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
