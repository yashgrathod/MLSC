import pandas as pd
import numpy as np
df = pd.read_excel('Exp1b/Logistic Smart Manufacturing Machine Failure Dataset 1000.xlsx')
Y = df.iloc[:,-1].replace({'Normal':0,'Failure':1}).values #incase class names given
z = 2.5 #or z = a+b*x , kuch bhi likhdena
P = 1/(1+np.exp(-z))
pred = "Failure" if P>=0.5 else "Normal"
print(f"Probability:{P}")
print(f"Predicted class:{pred}")

#Code
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# 1. Load Dataset & Convert Class Names to 0/1
df = pd.read_excel('Exp1b/Logistic Smart Manufacturing Machine Failure Dataset 1000.xlsx')
X = df.iloc[:, :-1].values
Y = df.iloc[:, -1].replace({'Normal': 0, 'Failure': 1}).values

# 2. Train Model & Predict for ALL rows
model = LogisticRegression(max_iter=1000).fit(X, Y)
Y_pred = model.predict(X)

# 3. Print Confusion Matrix + Accuracy, Precision, Recall, F1 (no tp/tn/fp/fn needed)
print("Confusion Matrix:\n", confusion_matrix(Y, Y_pred))
print("\nClassification Report:\n", classification_report(Y, Y_pred))

z_line = np.linspace(-10, 10, 100) #linspace stands for linearly spaced numbers. It generates 100 evenly spaced numbers starting at -10 and ending at +10 (-10, -9.8, -9.6, ..., +10).
p_line = 1 / (1 + np.exp(-z_line))
plt.plot(z_line, p_line)
plt.show()