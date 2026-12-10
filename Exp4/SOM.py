import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("Exp4/AirQualityUCI.csv",sep=";",decimal=",").replace(-200,np.nan).dropna()
X = df.select_dtypes(include="number").values
X = (X-X.min(0))/(X.max(0)-X.min(0))

w = np.array([
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3, 0.4],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.9, 0.8, 0.7, 0.6]
])
lr = 0.5
for x in X:
    m = np.argmin(np.linalg.norm(w-x,axis=1))
    w[m]+= lr*(x-w[m])

g = np.zeros(len(w))
for x in X:
    g[np.argmin(np.linalg.norm(w-x,axis=1))]+=1
plt.imshow(g.reshape(1,len(w)))
plt.colorbar()
plt.show()