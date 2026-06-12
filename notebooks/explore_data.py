import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt
import seaborn as sns

# Realistic loan dataset banana
np.random.seed(42)
n = 1000

data = {
    'age': np.random.randint(22, 65, n),
    'income': np.random.randint(25000, 150000, n),
    'loan_amount': np.random.randint(5000, 50000, n),
    'credit_score': np.random.randint(300, 850, n),
    'employment_years': np.random.randint(0, 30, n),
    'existing_debt': np.random.randint(0, 30000, n),
}

df = pd.DataFrame(data)

# Loan approved ya nahi - logic based
df['approved'] = (
    (df['credit_score'] > 600) &
    (df['income'] > 40000) &
    (df['existing_debt'] < 15000)
).astype(int)

# Save karo
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', 'data', 'loan_data.csv')
df.to_csv(data_path, index=False)

print("Dataset ready!")
print(df.head())
print(f"\nTotal records: {len(df)}")
print(f"Approved: {df['approved'].sum()}")
print(f"Rejected: {len(df) - df['approved'].sum()}")