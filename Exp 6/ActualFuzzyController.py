import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

#1. Inputs & Output (Mamdani + Centroid)
t = ctrl.Antecedent(np.arange(0,41,1),'t')
h = ctrl.Antecedent(np.arange(0,101,1),'h')
f = ctrl.Consequent(np.arange(0,101,1),'f',defuzzify_method='centroid')

#Membership functions (if not given specifically , use trapmf->trimf>trapmf)
t['low'] = fuzz.trapmf(t.universe,[0,0,15,25])
t['med'] = fuzz.trimf(t.universe,[15,25,35])
t['high'] = fuzz.trapmf(t.universe,[25,35,40,40])

h['low'] = fuzz.trapmf(h.universe,[0,0,25,50])
h['med'] = fuzz.trimf(h.universe,[25,50,75])
h['high'] = fuzz.trapmf(h.universe,[50,75,100,100])

f['slow'] = fuzz.trapmf(f.universe,[0,0,25,50])
f['med'] = fuzz.trimf(f.universe,[25,50,75])
f['fast'] = fuzz.trapmf(f.universe,[50,75,100,100])

#Mamdani Rules where & = AND , | = OR
r1 = ctrl.Rule(t['low'] & h['low'],f['slow'])
r2 = ctrl.Rule(t['med'] | h['med'],f['med'])
r3 = ctrl.Rule(t['high'] | h['high'],f['fast'])

#Compute and print the output
cs = ctrl.ControlSystem([r1,r2,r3])
sim = ctrl.ControlSystemSimulation(cs)
sim.input['t'] = float(input("Enter temperature"))
sim.input['h'] = float(input("Enter humidity"))
sim.compute()
s = sim.output['f']
d = "Slow" if s < 40 else "Medium" if s<70 else "Fast"
print(f"Fan Speed:{s} with d={d}")
f.view(sim=sim)
plt.show()


