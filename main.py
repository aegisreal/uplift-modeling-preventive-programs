import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
import xgboost as xgb
import shap
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import linregress

# Simulate preventive program outcomes
n = 500
df = pd.DataFrame({
    'participant_id': range(n),
    'baseline_risk_score': np.random.beta(2, 2, n),
    'age': np.random.randint(30, 70, n),
    'intervention_group': np.random.binomial(1, 0.5, n),
    'follow_up_months': 12
})

# Simulate outcomes using treatment effect
effect = 0.3  # program reduces risk
df['final_risk_score'] = (
    df['baseline_risk_score'] -
    effect * df['intervention_group'] +
    np.random.normal(0, 0.05, n)
)

# Causal estimation: uplift modeling
from sklift.models import ClassTransformation
# (In production: use uplift tree or meta-learners)
# For demo: estimate ATE
ate = df[df['intervention_group'] == 1]['final_risk_score'].mean() - \
      df[df['intervention_group'] == 0]['final_risk_score'].mean()

cost_per_person = 120
baseline_risk_reduction = df[df['intervention_group']==0]['baseline_risk_score'].mean()
actual_reduction = df[df['intervention_group']==1]['final_risk_score'].mean()

# Value created = lives improved × economic value
value_per_case_averted = 10_000  # DALY monetized
cases_averted = (baseline_risk_reduction - actual_reduction) * n
total_value = cases_averted * value_per_case_averted
investor_return = 0.2 * total_value / (cost_per_person * n)  # 20% share

print(f"Estimated Investor Return: {investor_return:.1%}")
print(f"Program Cost: ${cost_per_person * n:,.0f}")
print(f"Total Health Value Generated: ${total_value:,.0f}")
