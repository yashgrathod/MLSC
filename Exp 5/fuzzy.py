import numpy as np

u = input("Universe: ").split()
A = np.array(input("Set A:").split(), float)
B = np.array(input("Set B:").split(), float)

# Fuzzy Operations
print("Union:", dict(zip(u, np.maximum(A, B).tolist())))
print("Intersection:", dict(zip(u, np.minimum(A, B).tolist())))
print("Complement A:", dict(zip(u, np.round(1 - A, 2).tolist())))
print("Complement B:", dict(zip(u, np.round(1 - B, 2).tolist())))
print("Difference b/w A and B:", dict(zip(u, np.round(np.minimum(A, 1 - B), 2).tolist())))

# Additional Fuzzy Operations
print("Bounded Sum:", dict(zip(u, np.round(np.minimum(1, A + B), 2).tolist())))
print("Bounded Difference:", dict(zip(u, np.round(np.maximum(0, A - B), 2).tolist())))
print("Algebraic Sum:", dict(zip(u, np.round(A + B - (A * B), 2).tolist())))
print("Algebraic Product:", dict(zip(u, np.round(A * B, 2).tolist())))