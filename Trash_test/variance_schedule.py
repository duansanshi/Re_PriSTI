import numpy as np
kesi = [0.0001,0.001,0.2,0.3,0.5,0.9]
phi = [1-s for s in kesi]

phi_bar = np.cumprod(phi)

print(phi_bar)