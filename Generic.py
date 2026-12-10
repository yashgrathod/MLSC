import matplotlib.pyplot as plt

vals = []                          # 1. Empty list BEFORE the loop

for i in range(n):
    # ... your experiment code ...
    vals.append(cost)              # 2. Save the number INSIDE the loop

plt.plot(vals, marker='o')         # 3. Plot AFTER the loop
plt.xlabel("Iteration")
plt.ylabel("Cost / Fitness")
plt.title("Convergence Graph")
plt.show()



#encoding and cleaning - read gemini chat
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Load & Clean missing values
df = pd.read_csv("file.csv").dropna()      # Use read_excel() for .xlsx

# 2. Split Input (X) and Output (y)
X = df.iloc[:, :-1]                        # Use 1:-1 if Col 0 is an ID/Sr.No.
y = df.iloc[:, -1]

# 3. Encode text columns to numbers (0/1)
X = pd.get_dummies(X)

# 4. Scale all numbers to the same range
X = StandardScaler().fit_transform(X)