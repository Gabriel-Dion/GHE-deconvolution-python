"""
Example of convolution on thermal response test data
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

# Add project path to python
project_path = os.path.dirname(os.path.abspath(__name__))
sys.path.insert(0, project_path)

from Functions.Convolution import conv_fct
from Functions.Utilitaries import rmse, figure_ini, color

# Import synthetic data
DATA = np.loadtxt('Data/Data.csv', delimiter=',', skiprows=1)
G = np.loadtxt('Data/gRef.csv', delimiter=',', skiprows=1)

t = DATA[:, 0]
temperature_in = DATA[:, 1]
temperature_out = DATA[:, 2]
g = G[:, 1]

# Convolution algorithm
f = np.diff(np.concatenate((np.array([0]), temperature_in-temperature_out)))
tic = perf_counter()                                        # Start timer
temperature_tmp = conv_fct(f, g)                            # Perform convolution
temperature_convolved = temperature_tmp+temperature_out[0]  # Compute the outlet temperature
toc = perf_counter()                                        # Stop timer

# Print and plot results
print(f'Temperature RMSE: {round(rmse(temperature_convolved-temperature_out),3)} [degC]\n')
print(f'Convolution time: {round(toc-tic,3)} [s]\n')

fig = figure_ini(1, 15, 10)
ax = fig.add_subplot(111)
ax.plot(t/(24*3600), temperature_out, color=color(0), lw=2, label='Reference')
ax.plot(t/(24*3600), temperature_convolved, color=color(1), lw=2, label='Convolved')
ax.set_xlabel('Time (d)')
ax.set_ylabel(r'Temperature ($^o$C)')
ax.legend(loc=0)
plt.show()
