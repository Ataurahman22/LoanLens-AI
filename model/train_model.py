import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Path setup
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'data', 'loan_data.csv')

# Data load karo
df = pd.read_csv(data_path)

# Features aur target alag karo
X = df.drop('approved', axis=1)
y = df['approved']

# Train/test split - 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model train karo
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test karo
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, predictions))

# Model save karo
model_path = os.path.join(script_dir, 'loan_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

print(f"\nModel saved: {model_path}")