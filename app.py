"""Chạy demo PetLens trên máy bằng python app.py."""

from petlens.app import app


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=False)
