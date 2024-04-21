"""
Example of deconvolution on thermal response test data
In python, run this file within the GHE-deconvolution-python project.
"""

import os, sys
import numpy as np

# Add project path to python
project_path = os.path.dirname(os.path.abspath(__name__))
sys.path.insert(0, project_path)

from Functions.Deconvolution import deconv_fct
from Functions.Utilitaries import rmse

# Import synthetic data
DATA = np.loadtxt('Data/Data.csv', delimiter=',', skiprows=1)
G = np.loadtxt('Data/gRef.csv', delimiter=',', skiprows=1)

t = DATA[:, 0]
temperature_in = DATA[:, 1]
temperature_out = DATA[:, 2]
g_ref = G[:, 1]

# Deconvolution algorithm
f = np.diff(np.concatenate((np.array([0]), temperature_in-temperature_out)))
temp = temperature_out-temperature_out[0]  # Experimental temperature to deconvolve
g, temp_deconv, *_ = deconv_fct(t, f, temp, n_nodes=50, tol=1e-4, c=2, fig_g0=False, fig_g=True)

# Print and plot results
print(f'Temperature RMSE: {round(rmse(temp_deconv-temp),3)} [degC]\n')
print(f'Transfer function RMSE: {round(rmse(temp_deconv-temp),3)} [degC]\n')
