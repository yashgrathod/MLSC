import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score

# 1. Load, encode text, and scale
df = pd.read_csv('Exp3/Telco_Customer_Churn.csv').dropna()
X = df.iloc[:, 1:-1]                    # Pick input columns (skip ID & target)
X = pd.get_dummies(X)                   # Convert text columns to 0/1
X = StandardScaler().fit_transform(X)   # Scale all numbers to same range
y = df.iloc[:, -1]

# 2. Split the data (80% Train, 20% Test)
X1, X2, y1, y2 = train_test_split(X, y, test_size=0.2, random_state=42)

# 3(a). SVM
m1 = SVC(probability=True).fit(X1, y1)
p1 = m1.predict(X2)
auc_svm = roc_auc_score(y2, m1.predict_proba(X2)[:, 1])

print("=== SVM ===")
print("Confusion Matrix:\n", confusion_matrix(y2, p1))
print("ROC-AUC Score:", round(auc_svm, 4))
print(classification_report(y2, p1))

# 3(b). Random Forest
m2 = RandomForestClassifier().fit(X1, y1)
p2 = m2.predict(X2)
auc_rf = roc_auc_score(y2, m2.predict_proba(X2)[:, 1])

print("=== Random Forest ===")
print("Confusion Matrix:\n", confusion_matrix(y2, p2))
print("ROC-AUC Score:", round(auc_rf, 4))
print(classification_report(y2, p2))

# 4. Plot Comparison Bar Graph (Accuracy & ROC-AUC) #not there mostly
acc_svm = accuracy_score(y2, p1) * 100
acc_rf  = accuracy_score(y2, p2) * 100

plt.bar(["SVM Acc", "RF Acc", "SVM AUC", "RF AUC"],
        [acc_svm, acc_rf, auc_svm * 100, auc_rf * 100],
        color=["blue", "green", "skyblue", "lightgreen"])
plt.ylabel("Score (%)")
plt.title("SVM vs Random Forest (Accuracy & ROC-AUC)")
plt.show()