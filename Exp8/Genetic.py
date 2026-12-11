import random
import numpy as np
def fitness(x):
    return x**2
n = int(input("Population size:"))
g = int(input("Generations:"))

#Initialization from 0 to 31 (5 bit = 0 to 31, 4 bit = 0 to 15)
chromosomes = []
for _ in range(n):
    chromosomes.append(random.randint(0,31))
for gen in range(1,g+1):
    #Selection
    chromosomes.sort(key=fitness,reverse=True)
    p1 = chromosomes[0]
    p2 = chromosomes[1]
    #Single point crossover
    b1 = format(p1,'05b') #converting random number to binary
    b2 = format(p2,'05b')
    pt = random.randint(1,4)
    # Two-Point Crossover (swap middle bits between index 1 and 4)
        #a, b = 1, 4
        #c1 = b1[:a] + b2[a:b] + b1[b:]
        #c2 = b2[:a] + b1[a:b] + b2[b:]
    c1 = b1[:pt] + b2[pt:]
    c2 = b2[:pt] + b1[pt:]
    #Bit-Flip Mutation (flip 1 random bit in c1)
    m = random.randint(0, 4)
    flipped = '1' if c1[m] == '0' else '0'
    c1 = c1[:m] + flipped + c1[m + 1:]
    #Children back to decimal
    child1 = int(c1,2)
    child2 = int(c2,2)
    #Replacement
    chromosomes = chromosomes + [child1, child2]
    chromosomes.sort(key=fitness, reverse=True)
    chromosomes = chromosomes[:n]
    best = max(chromosomes,key=fitness)
    avg = np.mean(fitness(np.array(chromosomes)))
    print(f"Generation {gen} with best fitness = {fitness(best)}")
    print("Avg Fitness:",avg)
