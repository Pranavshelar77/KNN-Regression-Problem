import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "knnregression.pkl", "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default (ranges come from the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 503, 4999, 1, 2800),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 1987),
    ("Lot_Size", "Lot size", 0.5, 5, 0.01, 2.8),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighborhood quality (1-10)", 1, 10, 1, 6),
]

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimator</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; max-width: 26rem; margin: 2rem auto; padding: 0 1rem; }
  label { display: block; margin-top: .9rem; }
  input, button { box-sizing: border-box; width: 100%; padding: .6rem; font: inherit; margin-top: .25rem; }
  button { margin-top: 1.4rem; background: #1f5c4a; color: #fff; border: 0; cursor: pointer; }
  output { display: block; font-size: 2rem; font-weight: 700; margin-top: 1.2rem; }
  .error { color: #c0392b; margin-top: 1rem; }
</style>
<h1>House price estimator</h1>
<form method="post">
  {% for name, label, lo, hi, step, default in fields %}
  <label>{{ label }}
    <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
           value="{{ values.get(name, default) }}" required>
  </label>
  {% endfor %}
  <button>Estimate price</button>
</form>
{% if price is not none %}<output>{{ "{:,.0f}".format(price) }}</output>{% endif %}
{% if error %}<p class="error">{{ error }}</p>{% endif %}
</html>"""


def predict(data):
    row = {}
    for name, label, lo, hi, *_ in FIELDS:
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Enter a number for {name}.")
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}.")
        row[name] = value
    X = pd.DataFrame([row])[list(model.feature_names_in_)]
    return float(model.predict(X)[0])


@app.route("/", methods=["GET", "POST"])
def home():
    price = error = None
    if request.method == "POST":
        try:
            price = predict(request.form)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, fields=FIELDS, values=request.form,
                                  price=price, error=error)


@app.post("/predict")
def api():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        return jsonify(predicted_price=predict(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.get("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(debug=False)