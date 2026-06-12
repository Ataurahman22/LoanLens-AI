from flask import Flask, request, render_template_string
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load model
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, '..', 'model', 'loan_model.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>LoanLens AI</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; display: flex; justify-content: center; padding: 40px; }
        .card { background: #1e293b; padding: 32px; border-radius: 16px; width: 420px; }
        h1 { color: #38bdf8; font-size: 24px; margin-top: 0; }
        label { display: block; margin: 14px 0 4px; font-size: 14px; color: #94a3b8; }
        input { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #e2e8f0; box-sizing: border-box; }
        button { width: 100%; margin-top: 20px; padding: 12px; background: #38bdf8; color: #0f172a; font-weight: bold; border: none; border-radius: 8px; cursor: pointer; font-size: 16px; }
        button:hover { background: #7dd3fc; }
        .approved { background: #064e3b; border: 1px solid #10b981; padding: 16px; border-radius: 8px; margin-top: 20px; }
        .rejected { background: #450a0a; border: 1px solid #ef4444; padding: 16px; border-radius: 8px; margin-top: 20px; }
        .advice { background: #1e3a5f; border: 1px solid #38bdf8; padding: 16px; border-radius: 8px; margin-top: 12px; }
        .advice strong { color: #7dd3fc; }
        .reason { font-size: 14px; color: #cbd5e1; margin-top: 8px; }
    </style>
</head>
<body>
    <div class="card">
        <h1>🏦 LoanLens AI</h1>
        <p style="color:#64748b; font-size:13px;">Explainable Credit Risk Engine</p>
        <form method="POST">
            <label>Age</label>
            <input type="number" name="age" required value="{{ form.age or '' }}">
            <label>Annual Income ($)</label>
            <input type="number" name="income" required value="{{ form.income or '' }}">
            <label>Loan Amount ($)</label>
            <input type="number" name="loan_amount" required value="{{ form.loan_amount or '' }}">
            <label>Credit Score (300-850)</label>
            <input type="number" name="credit_score" required value="{{ form.credit_score or '' }}">
            <label>Employment Years</label>
            <input type="number" name="employment_years" required value="{{ form.employment_years or '' }}">
            <label>Existing Debt ($)</label>
            <input type="number" name="existing_debt" required value="{{ form.existing_debt or '' }}">
            <button type="submit">Analyze Application</button>
        </form>

        {% if result %}
        <div class="{{ 'approved' if result == 'APPROVED' else 'rejected' }}">
            <strong>Decision: {{ result }}</strong>
            <div class="reason">Confidence: {{ confidence }}%</div>
            {% for r in reasons %}
            <div class="reason">• {{ r }}</div>
            {% endfor %}
        </div>
        {% if advice %}
        <div class="advice">
            <strong>💡 How to Improve Your Chances</strong>
            {% for a in advice %}
            <div class="reason">• {{ a }}</div>
            {% endfor %}
        </div>
        {% endif %}
        {% endif %}
    </div>
</body>
</html>
"""

def generate_reasons(data, prediction):
    """Plain-English explanation of the decision."""
    reasons = []
    if data['credit_score'] < 600:
        reasons.append(f"Credit score ({data['credit_score']}) is below the typical approval threshold of 600.")
    else:
        reasons.append(f"Credit score ({data['credit_score']}) meets the approval threshold.")

    if data['existing_debt'] > 15000:
        reasons.append(f"Existing debt (${data['existing_debt']:,}) is high relative to typical approved applicants.")
    else:
        reasons.append(f"Existing debt (${data['existing_debt']:,}) is within acceptable range.")

    if data['income'] < 40000:
        reasons.append(f"Annual income (${data['income']:,}) is below the typical approval threshold.")
    else:
        reasons.append(f"Annual income (${data['income']:,}) supports the application.")

    return reasons

def generate_improvement_advice(data, model):
    """If rejected, find what changes would flip the decision to approved."""
    advice = []

    # Test 1: Better credit score
    if data['credit_score'] < 650:
        test = data.copy()
        test['credit_score'] = 650
        if model.predict(pd.DataFrame([test]))[0] == 1:
            advice.append(f"Improving your credit score from {data['credit_score']} to 650+ could qualify you for approval.")

    # Test 2: Lower debt
    if data['existing_debt'] > 10000:
        test = data.copy()
        test['existing_debt'] = 10000
        if model.predict(pd.DataFrame([test]))[0] == 1:
            advice.append(f"Reducing your existing debt from ${data['existing_debt']:,} to under $10,000 could qualify you for approval.")

    # Test 3: Both together
    if not advice:
        test = data.copy()
        test['credit_score'] = max(data['credit_score'], 650)
        test['existing_debt'] = min(data['existing_debt'], 10000)
        if model.predict(pd.DataFrame([test]))[0] == 1:
            advice.append("A combination of improving your credit score to 650+ and reducing debt below $10,000 could qualify you for approval.")

    # Test 4: Smaller loan
    if not advice and data['loan_amount'] > 10000:
        test = data.copy()
        test['loan_amount'] = 10000
        if model.predict(pd.DataFrame([test]))[0] == 1:
            advice.append("Applying for a smaller loan amount (under $10,000) could improve your approval chances.")

    if not advice:
        advice.append("Multiple factors need improvement. Consider speaking with a financial advisor about credit repair and debt reduction strategies.")

    return advice

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    confidence = None
    reasons = []
    advice = []
    form = {}

    if request.method == 'POST':
        form = {
            'age': int(request.form['age']),
            'income': int(request.form['income']),
            'loan_amount': int(request.form['loan_amount']),
            'credit_score': int(request.form['credit_score']),
            'employment_years': int(request.form['employment_years']),
            'existing_debt': int(request.form['existing_debt']),
        }

        X = pd.DataFrame([form])
        prediction = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        result = 'APPROVED' if prediction == 1 else 'REJECTED'
        confidence = round(max(proba) * 100, 1)
        reasons = generate_reasons(form, prediction)

        if result == 'REJECTED':
            advice = generate_improvement_advice(form, model)

    return render_template_string(HTML, result=result, confidence=confidence, reasons=reasons, advice=advice, form=form)

if __name__ == '__main__':
    app.run(debug=True)