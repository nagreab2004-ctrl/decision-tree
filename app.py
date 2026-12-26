import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# decision.pkl must be in the same folder as app.py
with open(Path(__file__).parent / "decision.pkl", "rb") as f:
    model = pickle.load(f)

# Category codes. These ASSUME sklearn's LabelEncoder (alphabetical order).
# Change them if your training notebook encoded the columns differently.
CATEGORIES = {
    "person_gender": {"female": 0, "male": 1},
    "person_education": {"Associate": 0, "Bachelor": 1, "Doctorate": 2,
                         "High School": 3, "Master": 4},
    "person_home_ownership": {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3},
    "loan_intent": {"DEBTCONSOLIDATION": 0, "EDUCATION": 1, "HOMEIMPROVEMENT": 2,
                    "MEDICAL": 3, "PERSONAL": 4, "VENTURE": 5},
    "previous_loan_defaults_on_file": {"No": 0, "Yes": 1},
}

# name: (label, minimum, maximum, step)
NUMBERS = {
    "person_age": ("Age (years)", 18, 100, 1),
    "person_income": ("Annual income", 1, 10_000_000, "any"),
    "person_emp_exp": ("Work experience (years)", 0, 80, 1),
    "loan_amnt": ("Loan amount", 1, 1_000_000, "any"),
    "loan_int_rate": ("Interest rate (%)", 0, 40, "any"),
    "cb_person_cred_hist_length": ("Credit history (years)", 0, 80, "any"),
    "credit_score": ("Credit score", 300, 850, 1),
}

LABELS = {
    "person_gender": "Gender",
    "person_education": "Education",
    "person_home_ownership": "Home ownership",
    "loan_intent": "Loan purpose",
    "previous_loan_defaults_on_file": "Previous loan default",
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan approval check</title>
<style>
  body{font-family:Verdana,sans-serif;background:#eef3f1;color:#14312b;margin:0;padding:24px}
  main{max-width:720px;margin:auto}
  form{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
  label{display:flex;flex-direction:column;gap:6px;font-size:14px}
  input,select,button{font:inherit;padding:10px;border:1px solid #8aa89f;border-radius:4px}
  button{grid-column:1/-1;background:#14584a;color:#fff;cursor:pointer}
  .msg{border-left:6px solid #14584a;background:#fff;padding:16px;margin-bottom:20px}
  .bad{border-color:#a8322a}
</style>
</head>
<body>
<main>
  <h1>Loan approval check</h1>
  {% if error %}<p class="msg bad">{{ error }}</p>{% endif %}
  {% if result %}<p class="msg {{ '' if result == 'Approved' else 'bad' }}">Model prediction: <strong>{{ result }}</strong></p>{% endif %}
  <form method="post">
    {% for name, (label, lo, hi, step) in numbers.items() %}
    <label>{{ label }}
      <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
             value="{{ values.get(name, '') }}" required>
    </label>
    {% endfor %}
    {% for name, options in categories.items() %}
    <label>{{ labels[name] }}
      <select name="{{ name }}">
        {% for option in options %}
        <option {{ 'selected' if values.get(name) == option }}>{{ option }}</option>
        {% endfor %}
      </select>
    </label>
    {% endfor %}
    <button type="submit">Check loan</button>
  </form>
</main>
</body>
</html>"""


def predict(data):
    """Turn raw input into the model's feature row and return the result."""
    row = {}
    for name, (label, lo, hi, _) in NUMBERS.items():
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Enter a number for {label}.")
        if not lo <= value <= hi:
            raise ValueError(f"{label} must be between {lo} and {hi}.")
        row[name] = value

    for name, options in CATEGORIES.items():
        choice = data.get(name)
        if choice not in list(options):
            raise ValueError(f"{LABELS[name]} must be one of: {', '.join(options)}.")
        row[name] = options[choice]

    # The model was trained with this as a fraction, so calculate it here
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)

    features = pd.DataFrame([row])[list(model.feature_names_in_)]
    # ASSUMES class 1 means approved and 0 means rejected
    return "Approved" if int(model.predict(features)[0]) == 1 else "Rejected"


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            result = predict(request.form)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, result=result, error=error,
                                  values=request.form, numbers=NUMBERS,
                                  categories=CATEGORIES, labels=LABELS)


@app.route("/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        return jsonify(prediction=predict(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    app.run(debug=True)
