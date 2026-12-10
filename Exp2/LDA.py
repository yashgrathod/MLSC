#Using a labeled dataset (such as bank marketing data where y indicates whether a client subscribed), implement Linear Discriminant Analysis (LDA) in Python to encode categorical features, split the data into training and testing sets, train the LDA classifier, evaluate its performance using accuracy and classification metrics, transform the features into LDA components, and plot the resulting projection.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score,classification_report
df = pd.read_csv('Exp2/bank_marketing.csv').dropna() 
X = pd.get_dummies(df.iloc[:,:-1]) #(If there is an ID column at index 0, use df.iloc[:, 1:-1].)
y = df.iloc[:,-1]
X1,X2,y1,y2 = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearDiscriminantAnalysis().fit(X1,y1)
p = model.predict(X2)
print("Accuracy:",accuracy_score(y2,p)*100)
print(classification_report(y2,p))
X_lda = model.transform(X)
print("LDA Shape:",X_lda.shape)
plt.scatter(range(len(X_lda)), X_lda) 
plt.show()