x = float(input("Enter initial value:"))
n = int(input("Enter number of iterations:"))
for i in range(1,n+1):
    f1 = 4*x**3 - 32
    f2 = 12*x**2
    x = x - (f1/f2)
    cost = x**4 - 32*x + 100 #Objective function 
    print(f"Iter {i}: x{i} = {x}, cost = {cost}")