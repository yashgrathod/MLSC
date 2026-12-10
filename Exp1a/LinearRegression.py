import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_excel('Exp1a/Regression Smart Manufacturing Machine Efficiency Dataset 1000.xlsx')

#iloc stands for integer location. It is a pandas tool used to select specific rows and columns from a table (df) using their position numbers (starting from 0) instead of their names.
#The basic rule is always: df.iloc[rows, columns]
X = df.iloc[:,0].values
Y = df.iloc[:,-1].values
x = np.sum(X)
x2 = np.sum(X**2)
y = np.sum(Y)
xy = np.sum(X*Y)
n = len(X)

#Linear Regression
b = (n*xy-x*y)/(n*x2-(x)**2)
a = (y-b*x)/n
print(f"Regression equation is: y = {a}+{b}x")
Y_pred = a + b*X   #for plotting
plt.scatter(X,Y) #actual data plotting
plt.plot(X,Y_pred,color="red")
plt.show()


