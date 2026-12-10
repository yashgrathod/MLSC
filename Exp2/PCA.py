import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
df = pd.read_csv('Exp2/AI4I Style Predictive Maintenance 10000 Records.csv')
X = df.select_dtypes(include='number').dropna()
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled) 
variance = pca.explained_variance_ratio_.cumsum()

print("Original:",X.shape)
print("Reduced:",X_pca.shape)
print("Lambdas (Eigenvalues):", pca.explained_variance_)
print("Variance Ratio (lambda/total):", pca.explained_variance_ratio_)
print("Cumulative Variance:", pca.explained_variance_ratio_.cumsum())
plt.plot(variance,marker='o')
plt.show()  
