from flask import Flask
import os

def create_app():
    app = Flask(__name__)

    # Buat folder output jika belum ada
    hasil_path = os.path.join("app", "static", "hasil")
    os.makedirs(hasil_path, exist_ok=True)

    from app.routes import api
    app.register_blueprint(api)

    return app
