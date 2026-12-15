"""Flask routes for CropLens AI Crop Disease Detection."""
from datetime import datetime
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import secrets

import click
from flask import (
    Flask, abort, current_app, flash, jsonify, redirect, render_template, request,
    send_file, session, url_for,
)
from werkzeug.exceptions import HTTPException

import storage
from disease_info import disease_info, get_disease_info
from disease_profiles import get_profile, validate_profile_coverage
from inference import Predictor, UploadError, make_preview, read_upload
from reports import build_report


BASE_DIR = Path(__file__).resolve().parent
APP_NAME = "CropLens | AI Crop Disease Detection"
SCREENING_NOTE = (
    "AI screening only. Model confidence is a score among the supported classes. "
    "Confirm suspected disease with a qualified agricultural adviser before acting."
)
UNCERTAINTY_NOTE = (
    "The model is uncertain. Try a clearer image of a single leaf in even light, "
    "and consider the alternative predictions."
)
ASYNC_HEADER = "X-CropLens-Upload"


def category_metadata(name):
    crop, disease = name.split("___", 1)
    display_names = {
        "Pepper,_bell": "Bell pepper",
        "Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot (Cercospora)",
        "Haunglongbing_(Citrus_greening)": "Huanglongbing (citrus greening)",
        "Spider_mites Two-spotted_spider_mite": "Two-spotted spider mites",
    }
    crop_label = display_names.get(crop, crop.replace("_", " "))
    disease_label = display_names.get(disease, disease.replace("_", " ").strip())
    return {"name": name, "crop": crop_label, "disease": disease_label[0].upper() + disease_label[1:],
            "healthy": disease == "healthy"}


def csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


def create_app(config=None):
    app = Flask(__name__)
    upload_max = 5 * 1024 * 1024
    app.config.from_mapping(
        DATABASE=Path(os.environ.get("CROPLENS_DATABASE", Path(app.instance_path) / "croplens.sqlite3")),
        MODEL_PATH=Path(os.environ.get("CROPLENS_MODEL", BASE_DIR / "crop_disease_vgg19.keras")),
        SECRET_KEY=os.environ.get("CROPLENS_SECRET_KEY"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("CROPLENS_SECURE_COOKIE") == "1",
        UPLOAD_MAX_BYTES=upload_max,
        MAX_CONTENT_LENGTH=upload_max + 64 * 1024,
        MAX_FORM_MEMORY_SIZE=128 * 1024,
        MAX_FORM_PARTS=8,
        MAX_IMAGE_PIXELS=16_000_000,
        LOW_CONFIDENCE_THRESHOLD=60,
    )
    if config:
        app.config.update(config)

    classes = json.loads((BASE_DIR / "class_names.json").read_text(encoding="utf-8"))
    if len(classes) != 38 or len(set(classes)) != 38 or set(classes) != set(disease_info):
        raise ValueError("The 38 model labels must match the disease information keys.")
    validate_profile_coverage(classes)
    app.extensions["categories"] = {name: category_metadata(name) for name in classes}
    app.extensions["predictor"] = Predictor(app.config["MODEL_PATH"], classes)

    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    stored_secret = storage.initialize(app.config["DATABASE"], create_secret=not app.secret_key)
    if not app.secret_key:
        app.secret_key = stored_secret
    app.teardown_appcontext(storage.close_db)
    app.logger.setLevel(logging.INFO)
    app.jinja_env.globals.update(
        csrf_token=csrf_token, app_name=APP_NAME, screening_note=SCREENING_NOTE,
        uncertainty_note=UNCERTAINTY_NOTE,
    )
    app.jinja_env.filters["timestamp"] = lambda value: datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M UTC")

    @app.before_request
    def require_csrf():
        if request.method == "POST" and request.endpoint in {"home", "analyze", "delete"}:
            supplied = request.form.get("csrf_token", "")
            expected = session.get("csrf_token")
            if not expected or not secrets.compare_digest(supplied.encode(), expected.encode()):
                abort(400, "This form expired. Refresh the page and try again.")

    @app.after_request
    def response_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self';"
        )
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "POST":
            return process_upload()
        counts, recent = storage.dashboard_data()
        healthy_categories = sum(item["healthy"] for item in app.extensions["categories"].values())
        return render_template("index.html", counts=counts, recent=recent, category_count=len(classes),
                               healthy_categories=healthy_categories)

    @app.route("/analyze", methods=["GET", "POST"])
    def analyze():
        if request.method == "POST":
            return process_upload()
        return render_template("analyze.html")

    @app.get("/history")
    def history():
        query = request.args.get("q", "").strip()[:120]
        crop = request.args.get("crop", "")
        category = request.args.get("category", "")
        categories = app.extensions["categories"]
        crops = list(dict.fromkeys(item["crop"] for item in categories.values()))
        crop = crop if crop in crops else ""
        category = category if category in categories else ""
        page = max(1, request.args.get("page", 1, type=int))
        rows, count, page, last_page = storage.history(query, crop, category, page, 12)
        return render_template("history.html", rows=rows, count=count, page=page, last_page=last_page,
                               query=query, crop=crop, category=category, crops=crops,
                               categories=categories.values())

    @app.get("/library")
    def catalog():
        categories = app.extensions["categories"]
        crops = list(dict.fromkeys(item["crop"] for item in categories.values()))
        query = request.args.get("q", "").strip()[:120]
        crop = request.args.get("crop", "")
        kind = request.args.get("kind", "")
        crop = crop if crop in crops else ""
        kind = kind if kind in {"issue", "healthy"} else ""
        groups = {}
        matches = {}
        for item in categories.values():
            if crop and item["crop"] != crop:
                continue
            if kind and item["healthy"] != (kind == "healthy"):
                continue
            profile = get_profile(item["name"])
            searchable = f"{item['crop']} {item['disease']} {profile['agent']} {profile['kind']} {item['name']}"
            if any(term not in searchable.casefold() for term in query.casefold().split()):
                continue
            match = item | {"details": profile}
            matches[item["name"]] = match
            groups.setdefault(item["crop"], []).append(match)

        active_profile = matches.get(request.args.get("category")) or next(iter(matches.values()), None)
        return render_template("catalog.html", groups=groups, active_profile=active_profile, crops=crops, crop=crop,
                               query=query, kind=kind, match_count=len(matches), category_count=len(classes))

    @app.get("/history/<uuid:record_id>")
    def result(record_id):
        record, predictions, details, low_confidence = prediction_details(record_id)
        return render_template("result.html", record=record, predictions=predictions,
                               details=details, low_confidence=low_confidence)

    @app.get("/history/<uuid:record_id>/image")
    def image(record_id):
        row = storage.find_image(str(record_id))
        if row is None:
            abort(404)
        return send_file(BytesIO(row["image"]), mimetype="image/jpeg")

    @app.get("/history/<uuid:record_id>/report.pdf")
    def report(record_id):
        record, predictions, _, low_confidence = prediction_details(record_id, include_image=True)
        pdf = build_report(record, predictions, get_profile(record["class_name"]), APP_NAME, SCREENING_NOTE,
                           UNCERTAINTY_NOTE if low_confidence else None)
        return send_file(pdf, mimetype="application/pdf", as_attachment=True,
                         download_name=f"croplens-{record_id.hex[:12]}.pdf")

    @app.get("/history/<uuid:record_id>/delete")
    def confirm_delete(record_id):
        record = storage.find_prediction(str(record_id))
        if record is None:
            abort(404)
        return render_template("delete.html", record=record)

    @app.post("/history/<uuid:record_id>/delete")
    def delete(record_id):
        if not storage.delete_prediction(str(record_id)):
            abort(404)
        flash("Prediction deleted.")
        return redirect(url_for("history"), code=303)

    @app.errorhandler(HTTPException)
    def http_error(error):
        if error.code == 413:
            return upload_problem("The image exceeds the 5 MB upload limit.", 413)
        if error.code == 400 and request.method == "POST" and request.endpoint in {"home", "analyze"}:
            return upload_problem(error.description, 400)
        descriptions = {
            400: "The request could not be processed. Open the page again and retry.",
            404: "This page or prediction could not be found.",
            405: "This action is unavailable for that page.",
        }
        return render_template("error.html", error_title=error.name,
                               message=descriptions.get(error.code, "The request could not be completed.")), error.code

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.error("Request failed on endpoint %s", request.endpoint, exc_info=error)
        if request.headers.get(ASYNC_HEADER) == "1":
            return jsonify(error="Something went wrong. Please try again."), 500
        return render_template("error.html", error_title="Something went wrong",
                               message="Please try again in a moment."), 500

    @app.cli.command("check-model")
    def check_model():
        predictor = app.extensions["predictor"]
        model = predictor.load()
        click.echo(f"Loaded {model.name}: {model.input_shape} -> {model.output_shape}. Class mapping verified.")

    return app


def upload_problem(message, status):
    if request.headers.get(ASYNC_HEADER) == "1":
        return jsonify(error=message), status
    return render_template("analyze.html", error=message), status


def process_upload():
    app = current_app
    try:
        filename, image = read_upload(request.files.get("file"), app.config["UPLOAD_MAX_BYTES"],
                                      app.config["MAX_IMAGE_PIXELS"])
    except UploadError as error:
        return upload_problem(str(error), 422)

    try:
        with image:
            predictions = app.extensions["predictor"].predict(image)
            preview = make_preview(image)
    except Exception:
        app.logger.exception("Leaf inference failed")
        return upload_problem("The analysis could not be completed. Try again or contact the workspace operator.", 503)

    best = app.extensions["categories"][predictions[0]["name"]]
    record_id = storage.save_prediction(filename, preview, best, predictions)
    target = url_for("result", record_id=record_id)
    if request.headers.get(ASYNC_HEADER) == "1":
        return jsonify(url=target), 201
    return redirect(target, code=303)


def prediction_details(record_id, include_image=False):
    record = storage.find_prediction(str(record_id), include_image=include_image)
    if record is None:
        abort(404)
    categories = current_app.extensions["categories"]
    predictions = [categories[item["name"]] | item for item in json.loads(record["top_predictions"])]
    low_confidence = record["confidence"] < current_app.config["LOW_CONFIDENCE_THRESHOLD"]
    details = get_disease_info(record["class_name"])
    return record, predictions, details, low_confidence


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
