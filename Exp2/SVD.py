#Q. An online movie streaming platform stores user ratings for thousands of movies, resulting in a large, sparse user-item rating matrix that slows down the recommendation engine. Using the given movie ratings dataset (userId, movieId, rating, timestamp), implement Singular Value Decomposition (SVD) in Python to build the user-movie matrix, reduce its dimensionality into latent factors, reconstruct the approximate rating matrix, calculate the reconstruction error (RMSE), and plot the explained variance.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD

df = pd.read_csv('Exp2/ratings.csv')
# 2. Build Matrix M (keep ONLY the line matching your exam CSV)
#df.pivot_table(values, index : WHO, columns: WHAT, fill_value=0)
M =  df.pivot_table('rating','userId','movieId',fill_value=0) # Ratings CSV
# M = df.select_dtypes(include='number').dropna()                # Normal CSV


#Applying SVD
svd = TruncatedSVD(n_components=20)
U = svd.fit_transform(M)
V = svd.components_
R = U @ V
print("Shapes:",M.shape,"->",U.shape,V.shape)
print("Variance:",svd.explained_variance_ratio_.sum())
print("RMSE:",np.sqrt(np.mean((M.values-R)**2)))
plt.scatter(U[:, 0], U[:, 1])
plt.show()