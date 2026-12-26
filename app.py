import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = Path(__file__).parent / "decision.pkl"
if not MODEL_PATH.exists():
    raise SystemExit(f"decision.pkl not found. Copy it to: {MODEL_PATH}")
with open(MODEL_PATH, "rb") as f:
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
<title>Loan Approval Predictor | Asmita Nagre</title>
<style>
  *{box-sizing:border-box}
  body{font-family:'Segoe UI',system-ui,sans-serif;background:#f2f4fb;color:#161b3d;margin:0}
  header{background:#1f2766;color:#fff;padding:32px 20px}
  header div,main{max-width:1040px;margin:auto}
  h1{margin:0 0 8px;font-size:2rem} h2{font-size:1.15rem;margin:0 0 16px}
  header p{margin:0;max-width:65ch;line-height:1.6}
  .stats{display:flex;flex-wrap:wrap;gap:28px;margin-top:20px} .stats b{display:block;font-size:1.5rem;color:#ffd166}
  main{display:grid;grid-template-columns:3fr 2fr;gap:20px;padding:20px}
  section{background:#fff;border:1px solid #dde1f0;border-radius:12px;padding:22px;margin-bottom:20px}
  form{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
  label{display:flex;flex-direction:column;gap:5px;font-size:.9rem;font-weight:600}
  input,select,button{font:inherit;padding:10px;border:1px solid #b9c0de;border-radius:8px;background:#fff;color:#161b3d}
  button{cursor:pointer} .main{grid-column:1/-1;background:#3b49c4;color:#fff;border:0;font-weight:700}
  .result{font-size:2rem;font-weight:800;margin:0} .ok{color:#0f7a4d} .bad{color:#b3261e}
  .track{background:#e6e9f6;border-radius:6px;height:10px;margin:4px 0 12px} .fill{background:#3b49c4;height:10px;border-radius:6px}
  li{margin-bottom:6px;font-size:.9rem} footer{text-align:center;padding:20px;font-size:.9rem}
  @media(max-width:760px){main{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div>
  <h1>Loan Approval Predictor</h1>
  <p>A machine learning web app that takes an applicant's profile, predicts the loan decision
     with a decision tree, and shows the rules behind it.</p>
  <div class="stats">
    <span><b>{{ n_features }}</b>input features</span>
    <span><b>{{ depth }}</b>tree depth</span>
    <span><b>{{ leaves }}</b>decision outcomes (leaves)</span>
  </div>
</div></header>
<main>
  <div>
    <section>
      <h2>Applicant details</h2>
      <p><button type="button" onclick="fill(0)">Load sample 1</button>
         <button type="button" onclick="fill(1)">Load sample 2</button></p>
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
        <button class="main" type="submit">Predict loan decision</button>
      </form>
    </section>
  </div>
  <div>
    <section aria-live="polite">
      <h2>Decision</h2>
      {% if error %}<p class="bad">{{ error }}</p>
      {% elif result %}
        <p class="result {{ 'ok' if result == 'Approved' else 'bad' }}">{{ result }}</p>
        <details open><summary>How the tree decided ({{ path|length }} checks)</summary>
          <ol>{% for step in path %}<li>{{ step }}</li>{% endfor %}</ol>
        </details>
      {% else %}<p>Fill in the form or load a sample to see a prediction.</p>{% endif %}
    </section>
    <section>
      <h2>What the model relies on most</h2>
      {% for label, pct in top %}
      {{ label }}: {{ pct }}%
      <div class="track"><div class="fill" style="width:{{ pct }}%"></div></div>
      {% endfor %}
    </section>
  </div>
</main>
<footer>Built by Asmita Balaji Nagre with Python, pandas, scikit-learn and Flask.<br>
Demo project, not financial advice.</footer>
<script>
const samples = [
 {person_age:25,person_income:60000,person_emp_exp:3,loan_amnt:10000,loan_int_rate:11,cb_person_cred_hist_length:4,
  credit_score:650,person_gender:"male",person_education:"Bachelor",person_home_ownership:"RENT",
  loan_intent:"EDUCATION",previous_loan_defaults_on_file:"No"},
 {person_age:25,person_income:60000,person_emp_exp:3,loan_amnt:30000,loan_int_rate:18,cb_person_cred_hist_length:4,
  credit_score:650,person_gender:"male",person_education:"Bachelor",person_home_ownership:"RENT",
  loan_intent:"EDUCATION",previous_loan_defaults_on_file:"No"}
];
function fill(i){
  for (const [name, value] of Object.entries(samples[i]))
    document.querySelector(`[name="${name}"]`).value = value;
}
</script>
</body>
</html>"""

TITLES = {**{k: v[0] for k, v in NUMBERS.items()}, **LABELS,
          "loan_percent_income": "Loan as share of income"}


def top_factors(count=5):
    pairs = zip(model.feature_names_in_, model.feature_importances_)
    ranked = sorted(pairs, key=lambda p: p[1], reverse=True)[:count]
    return [(TITLES[name], round(float(score) * 100, 1)) for name, score in ranked]


def explain(features):
    """List the rules this applicant passed through, from root to leaf."""
    tree = model.tree_
    steps = []
    for node in model.decision_path(features).indices:
        if tree.children_left[node] == -1:  # leaf
            continue
        index = tree.feature[node]
        name = model.feature_names_in_[index]
        value, limit = features.iloc[0, index], tree.threshold[node]
        if name in CATEGORIES:
            chosen = [k for k, v in CATEGORIES[name].items() if v == value][0]
            steps.append(f"{TITLES[name]} is {chosen}")
        else:
            sign = "at most" if value <= limit else "above"
            steps.append(f"{TITLES[name]} is {sign} {round(float(limit), 3):g}")
    return steps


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
    result = "Approved" if int(model.predict(features)[0]) == 1 else "Rejected"
    return result, features


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    path = []
    if request.method == "POST":
        try:
            result, features = predict(request.form)
            path = explain(features)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, result=result, error=error,
                                  values=request.form, numbers=NUMBERS,
                                  categories=CATEGORIES, labels=LABELS,
                                  path=path, top=top_factors(),
                                  n_features=model.n_features_in_,
                                  depth=model.get_depth(),
                                  leaves=model.get_n_leaves())


@app.route("/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        return jsonify(prediction=predict(data)[0])
    except ValueError as e:
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    app.run(debug=False)
