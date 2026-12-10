# Design and implement a Fuzzy Logic Controller in Python to control the ventilation Fan Speed (0–100%) of a pharmaceutical manufacturing room based on two inputs: Temperature (0–40°C) and Humidity (0–100%).
# Define Low, Medium, and High membership functions and apply the following fuzzy inference rules:
# IF Temperature is Low AND Humidity is Low THEN Fan Speed is Slow
# IF Temperature is Medium OR Humidity is Medium THEN Fan Speed is Medium
# IF Temperature is High OR Humidity is High THEN Fan Speed is Fast
# Accept crisp Temperature and Humidity values from the user, defuzzify the output, and display the final Fan Speed (%) and decision (Slow / Medium / Fast). Test for (18, 30), (27, 55), (34, 70), and (38, 85).

import numpy as np
import matplotlib.pyplot as plt
#Take crisp inputsw     
t = float(input("Temperature:"))
h = float(input("Humidity:"))

#Fuzzification (Ratt le)
tl = np.interp(t,[15,25],[1,0])
tm = np.interp(t,[15,25,35],[0,1,0])
th = np.interp(t,[25,35],[0,1])
hl = np.interp(h,[25,50],[1,0])
hm = np.interp(h,[25,50,75],[0,1,0])
hh = np.interp(h,[50,75],[0,1])

#Inference Engine
slow = min(tl,hl)
medium = max(tm,hm)
fast = max(th,hh)

#Defuzzification
speed = (slow*20)+(medium*50)+(fast*90)/(slow+medium+fast)
d = "Slow" if speed<40 else "Medium" if speed < 70 else "Fast"
print(f"Fan Speed:{speed:.2f},{d}")

plt.plot([0, 15, 25],  [1, 1, 0], label='Low')
plt.plot([15, 25, 35], [0, 1, 0], label='Med')
plt.plot([25, 35, 40], [0, 1, 1], label='High')
plt.title("Temperature Membership Function")
plt.legend()
plt.show()