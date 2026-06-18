from flask import Flask, request, jsonify, render_template, redirect, url_for
import os
import joblib
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# INISIALISASI FLASK
# ============================================================

app = Flask(__name__)

# ============================================================
# LOAD MODEL
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "model_random_forest.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
FITUR_PATH = os.path.join(BASE_DIR, "models", "fitur_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    feature_names = joblib.load(FITUR_PATH)

    print("✅ Model berhasil dimuat")
    print("✅ Encoder berhasil dimuat")
    print("✅ Fitur berhasil dimuat")
    print("Fitur (urutan harus SAMA dengan fitur_input di /predict):")
    for i, f in enumerate(feature_names):
        print(f"  [{i}] {f}")
    print("Label :", list(label_encoder.classes_))

except Exception as e:
    print("❌ Gagal memuat model")
    print(str(e))

# ============================================================
# MAPPING KATEGORIKAL
# ============================================================

JENIS_KELAMIN_MAP = {
    "Laki-laki": 0,
    "Perempuan": 1
}

STATUS_MAHASISWA_MAP = {
    "Bekerja": 0,
    "Mahasiswa": 1
}

STATUS_NIKAH_MAP = {
    "Belum Menikah": 0,
    "Menikah": 1
}

# ============================================================
# ROUTE LANDING PAGE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict-page")
def predict_page():
    return redirect(url_for("home"))

# ============================================================
# API PREDIKSI
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                "status": "error",
                "message": "Data tidak diterima"
            })

        # ====================================================
        # AMBIL DATA INPUT
        # ====================================================

        jenis_kelamin = str(data.get("jenis_kelamin", "")).strip()
        status_mahasiswa = str(data.get("status_mahasiswa", "")).strip()
        umur = float(data.get("umur", 0))
        status_nikah = str(data.get("status_nikah", "")).strip()
        ipk = float(data.get("ipk", 0))

        ips_1 = float(data.get("ips_1", 0))
        ips_2 = float(data.get("ips_2", 0))
        ips_3 = float(data.get("ips_3", 0))
        ips_4 = float(data.get("ips_4", 0))
        ips_5 = float(data.get("ips_5", 0))
        ips_6 = float(data.get("ips_6", 0))
        ips_7 = float(data.get("ips_7", 0))
        ips_8 = float(data.get("ips_8", 0))

        # ====================================================
        # VALIDASI
        # ====================================================

        if umur < 17 or umur > 60:
            return jsonify({
                "status": "error",
                "message": "Umur harus 17 - 60 tahun"
            })

        if ipk < 0 or ipk > 4:
            return jsonify({
                "status": "error",
                "message": "IPK harus antara 0 - 4"
            })

        daftar_ips = [
            ips_1, ips_2, ips_3, ips_4,
            ips_5, ips_6, ips_7, ips_8
        ]

        for i, nilai in enumerate(daftar_ips, start=1):

            if nilai < 0 or nilai > 4:
                return jsonify({
                    "status": "error",
                    "message": f"IPS {i} harus antara 0 - 4"
                })

        # ====================================================
        # ENCODING
        # ====================================================

        jk = JENIS_KELAMIN_MAP.get(jenis_kelamin)
        sm = STATUS_MAHASISWA_MAP.get(status_mahasiswa)
        sn = STATUS_NIKAH_MAP.get(status_nikah)

        if jk is None:
            return jsonify({
                "status": "error",
                "message": "Jenis kelamin tidak valid"
            })

        if sm is None:
            return jsonify({
                "status": "error",
                "message": "Status mahasiswa tidak valid"
            })

        if sn is None:
            return jsonify({
                "status": "error",
                "message": "Status nikah tidak valid"
            })

        # ====================================================
        # SUSUN FITUR — urutan mengikuti feature_names dari PKL
        # ====================================================

        # Map nama kolom ke nilai (sesuaikan nama kolom dengan dataset training)
        fitur_dict = {
            "JENIS_KELAMIN"  : jk,
            "STATUS_MAHASISWA": sm,
            "UMUR"           : umur,
            "STATUS_NIKAH"   : sn,
            "IPS_1"          : ips_1,
            "IPS_2"          : ips_2,
            "IPS_3"          : ips_3,
            "IPS_4"          : ips_4,
            "IPS_5"          : ips_5,
            "IPS_6"          : ips_6,
            "IPS_7"          : ips_7,
            "IPS_8"          : ips_8,
            "IPK"            : ipk,
        }

        # Validasi: semua fitur dari model tersedia di dict
        missing = [f for f in feature_names if f not in fitur_dict]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Fitur tidak dikenali: {missing}. Cek nama kolom di fitur_dict vs feature_names."
            })

        # Susun nilai sesuai urutan feature_names (penting!)
        fitur_input = [fitur_dict[f] for f in feature_names]

        if len(fitur_input) != len(feature_names):
            return jsonify({
                "status": "error",
                "message": f"Jumlah fitur tidak cocok ({len(fitur_input)} vs {len(feature_names)})"
            })

        # ====================================================
        # DATAFRAME
        # ====================================================

        X = pd.DataFrame(
            [fitur_input],
            columns=feature_names
        )

        # ====================================================
        # PREDIKSI
        # ====================================================

        prediksi_encoded = model.predict(X)[0]

        probabilitas = model.predict_proba(X)[0]

        hasil = label_encoder.inverse_transform(
            [prediksi_encoded]
        )[0]

        prob_tepat = 0
        prob_terlambat = 0

        for kelas, prob in zip(label_encoder.classes_, probabilitas):

            if kelas == "TEPAT":
                prob_tepat = round(prob * 100, 2)

            elif kelas == "TERLAMBAT":
                prob_terlambat = round(prob * 100, 2)

        # ====================================================
        # RESPONSE
        # ====================================================

        return jsonify({
            "status": "success",
            "prediksi": hasil,
            "prob_tepat": prob_tepat,
            "prob_terlambat": prob_terlambat
        })

    except ValueError as e:

        return jsonify({
            "status": "error",
            "message": f"Input tidak valid : {str(e)}"
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": f"Server Error : {str(e)}"
        })

# ============================================================
# JALANKAN FLASK
# ============================================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=True
    )
    import os

