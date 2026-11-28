"""Flask app for a simple Market Basket Analysis project."""

import csv
import io
import pickle
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

from ml.preprocess import load_transactions
from ml.mine_rules import mine_association_rules, recommend_products

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "transactions.csv"
MODEL_FILE = BASE_DIR / "models" / "rules.pkl"
basket_data = None
rules_data = None


def save_rules():
    """Save the latest rules for later use."""
    MODEL_FILE.parent.mkdir(exist_ok=True)
    with open(MODEL_FILE, "wb") as file:
        pickle.dump(rules_data, file)


def analyse_dataset(min_support=0.03, min_confidence=0.30, min_lift=1.0, max_length=3, sort_by="lift"):
    """Mine rules from the active data."""
    global rules_data
    rules_data = mine_association_rules(
        basket_data["encoded"], min_support, min_confidence, min_lift, max_length, sort_by
    )
    save_rules()
    return rules_data


def load_sample_data():
    """Load the included example transaction file."""
    global basket_data
    basket_data = load_transactions(DATA_FILE)
    analyse_dataset()


load_sample_data()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/data")
def get_data():
    return jsonify({"summary": basket_data["summary"], "rules": rules_data})


@app.route("/api/analyse", methods=["POST"])
def analyse():
    values = request.get_json() or {}
    try:
        support = float(values.get("min_support", 0.03))
        confidence = float(values.get("min_confidence", 0.30))
        lift = float(values.get("min_lift", 1.0))
        max_length = int(values.get("max_length", 3))
        sort_by = values.get("sort_by", "lift")
        if not 0 < support <= 1 or not 0 < confidence <= 1 or lift < 0 or max_length < 2 or max_length > 5 or sort_by not in {"lift", "confidence", "support"}:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Please enter valid mining values."}), 400
    return jsonify({"rules": analyse_dataset(support, confidence, lift, max_length, sort_by)})


@app.route("/api/upload", methods=["POST"])
def upload():
    global basket_data
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "Please choose a CSV file."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400
    upload_path = BASE_DIR / "data" / "uploaded_transactions.csv"
    file.save(upload_path)
    try:
        basket_data = load_transactions(upload_path, secure_filename(file.filename))
        analyse_dataset()
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"summary": basket_data["summary"], "rules": rules_data})


@app.route("/api/recommend", methods=["POST"])
def recommend():
    selected_items = (request.get_json() or {}).get("items", [])
    if not isinstance(selected_items, list):
        return jsonify({"error": "Items must be a list."}), 400
    return jsonify({"recommendations": recommend_products(rules_data["all_rules"], selected_items)})


@app.route("/api/reset", methods=["POST"])
def reset():
    load_sample_data()
    return jsonify({"summary": basket_data["summary"], "rules": rules_data})


@app.route("/api/export")
def export_rules():
    """Download the current association rules as a CSV file."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["If customer buys", "Then suggest", "Support", "Confidence", "Lift"])
    for rule in rules_data["all_rules"]:
        writer.writerow([
            ", ".join(rule["antecedents"]),
            ", ".join(rule["consequents"]),
            rule["support"], rule["confidence"], rule["lift"],
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=association_rules.csv"},
    )


if __name__ == "__main__":
    app.run(debug=True)
