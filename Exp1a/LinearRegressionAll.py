import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Load Dataset
df = pd.read_excel('Exp1a/Regression Smart Manufacturing Machine Efficiency Dataset 1000.xlsx')

# 2. Split into Input (X) and Output (y)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 3. Train Model & Predict
model = LinearRegression().fit(X, y)
y_pred = model.predict(X)

# 4. Calculate MAE, MSE, RMSE, R2
mae  = np.mean(np.abs(y - y_pred))
mse  = np.mean((y - y_pred) ** 2)
rmse = np.sqrt(mse)
r2   = model.score(X, y)

print("Intercept (b):", model.intercept_) #y = ax+b
print("Slopes (a):", model.coef_)
print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")

# 5. Plot Actual vs Predicted
plt.scatter(y, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red')
plt.xlabel("Actual Y")
plt.ylabel("Predicted Y")
plt.show()