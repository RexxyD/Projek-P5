from flask import Blueprint, request, render_template, jsonify
import cv2
import numpy as np
import base64

from app.services.preprocess import preprocess_image
from app.services.kmeans_segmentation import segment_image_kmeans
from app.services.leaf_detection import detect_leaf
from app.services.logger import app_log

api = Blueprint("api", __name__)

# ===========================
# HOME PAGE
# ===========================
@api.route("/")
def home():
    return render_template("index.html")


# ===========================
# UPLOAD & SEGMENT IMAGE
# ===========================
@api.route("/upload-leaf", methods=["POST"])
def upload_leaf():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Tidak ada file gambar"}), 400

        # Ambil nilai k
        k_value = int(request.form.get("k", 5))

        # Baca file
        file = request.files["file"]
        img_bytes = file.read()

        img_np = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Gambar tidak valid"}), 400

        # Base64 original
        _, buf_org = cv2.imencode(".jpg", frame)
        original_b64 = base64.b64encode(buf_org).decode("utf-8")

        # Preprocess (RGB 400x400)
        processed = preprocess_image(frame)  # output sudah RGB

        # Jalankan KMeans
        segmented, labels, centers = segment_image_kmeans(
            processed,
            k=k_value,
            return_centers=True
        )

        # =============================
        #   CLASSIFY CLUSTERS (Hijau = sehat)
        # =============================
        cluster_info = []
        for i, c in enumerate(centers):
            r, g, b = c
            if g > r and g > b:
                status = "Daun Sehat"
            elif r > g and r > b:
                status = "Daun Sakit"
            else:
                status = "Daun Kuning (Mulai Sakit)"

            cluster_info.append({
                "cluster": i,
                "color": c.tolist(),
                "status": status
            })

        # =============================
        #   GENERATE CLUSTER IMAGES
        # =============================
        ph, pw = processed.shape[:2]
        flat = processed.reshape((-1, 3))

        cluster_images = []

        for i in range(k_value):
            cluster_img = np.zeros_like(flat)
            mask = (labels.flatten() == i)
            cluster_img[mask] = centers[i]

            cluster_img = cluster_img.reshape((ph, pw, 3))

            _, buf_c = cv2.imencode(".jpg", cluster_img)
            cluster_b64 = base64.b64encode(buf_c).decode("utf-8")
            cluster_images.append(cluster_b64)

        # =============================
        #   MASK SEHAT – SAKIT
        # =============================
        mask = detect_leaf(segmented, labels)
        _, buf_mask = cv2.imencode(".jpg", mask)
        mask_b64 = base64.b64encode(buf_mask).decode("utf-8")

        # =============================
        #   RETURN JSON
        # =============================
        return jsonify({
            "success": True,
            "k_used": k_value,
            "original": original_b64,
            "clusters": cluster_images,
            "cluster_info": cluster_info,
            "mask": mask_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

