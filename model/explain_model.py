import pandas as pd
import os
import pickle
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'data', 'loan_data.csv')
model_path = os.path.join(script_dir, 'loan_model.pkl')

# Load model aur data
with open(model_path, 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv(data_path)
X = df.drop('approved', axis=1)

# SHAP explainer - yeh batata hai model ne KYUN decide kiya
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Ek customer ka example lo
customer = X.iloc[[0]]
prediction = model.predict(customer)[0]

print("Customer Details:")
print(customer.to_string(index=False))
print(f"\nDecision: {'APPROVED' if prediction == 1 else 'REJECTED'}")

# Feature importance - overall kya matter karta hai
importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance (what drives the model's decisions):")
print(importance.to_string(index=False))

# Plot save karo
plt.figure()
shap.summary_plot(shap_values[:, :, 1], X, show=False)
plt.savefig(os.path.join(script_dir, 'shap_summary.png'), bbox_inches='tight', dpi=100)
print("\nSHAP plot saved: shap_summary.png")