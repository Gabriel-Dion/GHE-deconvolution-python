# -*- coding: utf-8 -*-
import numpy as np
import scipy as sc
from scipy.optimize import minimize
from scipy.interpolate import pchip_interpolate as pchip
import matplotlib.pyplot as plt
from time import perf_counter

from .Convolution import conv_fft
from .Utilitaries import rmse
from .Fig import figure_ini, color


def deconv(t, f, temp_outlet, n_nodes=35, tol=1e-3, c=2, fig_g0=False, fig_g=False):
    """
    Optimization algorithm to perform deconvolution on the experimental data
    extracted from a TRT to recover a short-term g-function (STgF).The
    function computes the estimated STgF and the estimated convolved
    temperature variations.

    :param t: Time vector starting at 0, with constant time step (see [1]) [s]
    :param f: Incremental temperature function [degC]
    :param temp_outlet: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :param n_nodes: (optional) Number of nodes to optimized on the transfer function (default is 30) [-]
    :param tol: (optional) Function tolerance for the minimisation solver (default is 1e-3) [-]
    :param c: (optinal) Choice of constraints (default 2):
        0: No constraint
        1: Positivity constraint
        2: Positivity and negative derivative slope constraints
    :param fig_g0: (optinal) Set to "True" to print a figure with the initial result
    :param fig_g: (optinal) Set to "True" to print a figure with final result

    :return:
        g: Interpolated estimated STgF obtained by deconvolution [-]
        temp_conv: Estimated convolved temperature using "g" [degC]
        rmse_temp: Root-mean square error between the convolved and experimental temperature [degC]
        g_opt: Output variables of the solver [-]
        time_dec: Computing time to converge [s]

    Notes:
    [1]: The inputs "t", "f" and "temp" must have constant time step for the
    deconvolution to work effectively. Otherwise, these vectors must be
    interpolated.
    [2]: The input "f" is the time derivative of the perturbation function, which
    can be $T_{in}-T_{out}$, $Q$ or $q$. The transfer function will be defined for
    the units of input used.

    Reference: Dion, G., Pasquier, P., & Marcotte, D. (2022). Deconvolution of
    experimental thermal response test data to recover short-term g-function.
    Geothermics, 100, 102302. https://doi.org/10.1016/j.geothermics.2021.102302
    """

    # 0 - Data validation
    tic = perf_counter()
    if len(t) != len(f) or len(t) != len(temp_outlet):
        raise TypeError("Inputs must have the same length.")
    if not isinstance(t, np.ndarray):
        t = np.array(t)
    if not isinstance(f, np.ndarray):
        f = np.array(f)
    if not isinstance(temp_outlet, np.ndarray):
        temp = np.array(temp_outlet)

    # 1 - Initial parameters
    n = len(t)
    idall = np.arange(n)
    temp_0 = np.array(temp_outlet[0])     # Initial guess of T_0

    # 2 - Define nodes positions
    nodes = set_nodes(n, n_nodes)
    n_nodes = len(nodes)

    # 2 - Compute the initial solution
    g0_full = deconv0(idall, f, temp_outlet-temp_0)
    g0 = g0_full[nodes]

    # 3 - Set weights for each term of the objective function to respect a 70, 15, 15 % proportion
    w = set_weight(g0_full, f, temp_outlet-temp_0)

    # 3 - Set linear inequality constraints and bounds
    bnds = ((0, None),)*n_nodes + (((temp_0-2), (temp_0+2)),)   # GD: Based on Elisa's script

    if c == 1 or c == 2:
        a, b = constraints(t, nodes, c)
        c1 = sc.sparse.csr_matrix(np.zeros(shape=(b.shape[0], 1)))  # GD: Based on Elisa's script
        a = sc.sparse.hstack([a, c1])   # GD: Based on Elisa's script
        const = ({'type': 'ineq', 'fun': lambda x: a@x-b})
    elif c == 0:
        const = []
    else:
        raise AttributeError('Parameter "c" must have a value of 0, 1 or 2.')

    # 4 - Set optimizer parameters
    opts = {'ftol': tol, 'disp': True}

    # 5 - Perform a combined minimization for the g function and T0
    ii = 0
    ii_max = 5
    temp_0_log = np.zeros(ii_max+1)
    while ii <= 5:
        # Added loop to iterate 5 times on T0
        temp_0_log[ii] = temp_0
        g_opt = minimize(obj_fun, np.append(g0, temp_0), (nodes, idall, f, temp_outlet, w),
                         method='SLSQP',
                         bounds=bnds, constraints=const, options=opts)
        temp_0 = g_opt.x[-1]
        ii += 1

    # 6 - Final interpolation and convolution
    g = pchip(nodes, g_opt.x[:-1], idall)
    temp_conv = conv_fft(f, g)
    rmse_temp = rmse(temp_conv-(temp_outlet-temp_0))

    # 7 - Deconvolution time
    toc = perf_counter()
    time_dec = toc-tic
    print('Total deconvolution time:', np.around(time_dec, decimals=2), 's')
    
    # 8 - Show figure depending on the options
    if fig_g0:     # Show a figure with the initial result
        temp_conv0 = conv_fft(f, g0_full)
        show_results(1, t, nodes, g0_full, temp_outlet, temp_conv0+temp_0)

    if fig_g:  # Show a figure with the final temperatures
        show_results(2, t, nodes, g, temp_outlet, temp_conv+temp_0)

    if fig_g0 or fig_g:
        plt.show()
    
    return g, temp_conv, rmse_temp, g_opt, time_dec


def set_nodes(n, n_nodes):
    """
    Function that sets the nodes' logarithmic position on the transfer function based on the provided value.
    :param n: Total number of data in the input vectors [-]
    :param n_nodes: Provided number of nodes desired on the transfer function
    :return nodes: The nodes defined on the transfer function [-]
    """

    n_tmp = n_nodes-1
    while True:
        nodes = (np.unique(np.trunc(np.geomspace(1, n, num=n_tmp)))-1).astype(int)
        n_set = len(nodes)

        if n_nodes == n_set:
            break
        else:
            n_tmp += 1
    return nodes


def deconv0(idall, f, temp):
    """
    Function that computes an initial guess of the deconvolution based on an
    infinite line source model.
    :param idall: Time vector in chronological order from 1 to len(time vector)
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :return g0full: Initial guess of the transfer function [-]
    """

    # 1 - Define objective function
    def obj_fun0(x, t, inc, temperature):
        return rmse(conv_fft(inc, x[0] * sc.special.expi(-x[1] / (t + 1))) -
                    temperature)

    # 2 - Perform the optimization on 2 parameters
    x0 = np.array([1., 1.])
    x_opt = minimize(obj_fun0, x0, (idall, f, temp), method='Nelder-Mead')

    # 3 - Extract nodes on the initial guess
    return x_opt.x[0]*sc.special.expi(-x_opt.x[1]/(idall+1))


def set_weight(g0_full, f, temp):
    """
    Set the weights of each term of the objective function based on the weights obtained with the initial guess.
    The wanted weights are so that e[0]~70%, e[1]~15% and e[2]~15%.
    :param g0_full: Initial guess of the transfer function [-]
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :return w: The weights of each term of the objective function to respect the desired proportion.
    """

    # 0 - Define the proportion for each term
    w0 = 0.7
    w1 = 0.15
    w2 = 0.15

    # 1 - Compute the initial transfer function derivatives
    dg = np.diff(g0_full)
    ddg = np.diff(g0_full, n=2)

    # 2 - Convolved temperatures
    temp_conv = conv_fft(f, g0_full)

    # 3 - Objective function with weights
    e = np.zeros(3)
    e[0] = rmse(temp_conv-temp)
    e[1] = rmse(dg)
    e[2] = rmse(ddg)

    # 4 - Set the objective function weights
    proportion_defined = np.array([w0, w1, w2])
    proportion_ini = np.array(e/np.sum(e))
    w = proportion_defined/proportion_ini
    return w


def constraints(t, nodes, constr):
    """
    Set the linear inequality constraints for the problem Ax <= b used in
    single-deconvolution.
    :param t: Time vector starting at 0, with constant time step (see [1]) [s]
    :param nodes: The nodes defined on the transfer function [-]
    :param constr: (optinal) Choice of constraints (default 2):
        1: A positive first derivative constraint (strictly growing function).
        2: A negative second derivative constraint after an inflexion point.
    :return:
        a: Linear inequality constraint matrix [MxN], where M is the number of
            inequalities and N is the number of nodes (nId).
        b: Vector [Mx1] of constraints to respect.
    """

    # 0 - Initial parameters
    n = len(nodes)

    # 1 - First constraint: positive first derivative
    a1 = sc.sparse.diags([-np.ones(n), np.ones(n-1)], [0, 1], shape=(n-1, n))
    b1 = np.zeros(n - 1)

    # 2 - Second constraint: negative second derivative on the last section
    # 2.1 - Find time at around 3h of TRT
    if np.max(t) >= 3600*3:
        nodes_c2 = np.argmin(np.abs(3600*3 - t[nodes]))  # Find at around 3h of TRT
    else:
        nodes_c2 = 0

    # 2.2 - Construct the second derivative a2 and b2
    a2 = np.zeros((n-2-nodes_c2, n))
    for kk in range(n - 2 - nodes_c2):
        c = (nodes[nodes_c2+kk+2]-nodes[nodes_c2+kk+1])/(nodes[nodes_c2+kk+1]-nodes[nodes_c2+kk])
        a2[kk, nodes_c2 + kk:nodes_c2 + kk + 3] = [-c, (1 + c), -1]
    a2 = sc.sparse.dia_matrix(a2)

    b2 = np.zeros(n - 2 - nodes_c2)  # [Mx1] vector with M=N-2

    # 3 - Setting the output constraints depending on the choice wanted
    if constr == 2:
        # Joining the first and second derivative constraint.
        a = sc.sparse.vstack((a1, a2))
        b = np.concatenate((b1, b2))
    elif constr == 1:
        a = a1
        b = b1
    else:
        raise AttributeError('Parameter "c" must have a value of 1 or 2.')

    return a, b


def obj_fun(g_iter, nodes, idall, f, temp, w):
    """
    Multi-objective function for the minimization of the stationary
    deconvolution.
    :param g_iter: Noded transfer function to be optimized [-]
    :param nodes: The nodes defined on the transfer function [-]
    :param idall: Time vector in chronological order from 1 to len(time vector)
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :param w: Weights for each term of the objective function [-]
    return sum(e): Multi-objective function value to minimize [-]
    """

    # 1 - Interpolation and derivate
    temp_0 = g_iter[-1]
    g_int = pchip(nodes, g_iter[:-1], idall)

    dg_int = np.diff(g_int)
    ddg_int = np.diff(g_int, n=2)

    # 2 - Convolved temperatures
    temp_conv = conv_fft(f, g_int)

    # 3 - Objective function with weights
    e = np.zeros(3)
    e[0] = w[0]*rmse(temp_conv-(temp-temp_0))
    e[1] = w[1]*rmse(dg_int)
    e[2] = w[2]*rmse(ddg_int)

    return np.sum(e)


def show_results(fig_number, t, nodes, g, temp, temp_conv):
    """
    Figure that shows the convolved temperature with the initial transfer
    function guess.
    :param fig_number: Number of the figure to plot [-]
    :param t: Time vector starting at 0, with constant time step [s]
    :param nodes: The nodes defined on the transfer function [-]
    :param g: Optimized transfer function [-]
    :param temp: Experimental temperatures [degC]
    :param temp_conv: Convolved temperatures [degC]
    :return: A figure
    """

    rms = rmse(temp_conv-temp)

    fig = figure_ini(fig_number, 17, 6)

    ax1 = fig.add_subplot(121)
    ax1.plot(t/(24*3600), g, color='k', label=r'$g$', markevery=nodes, marker='o', markersize=5, fillstyle='none')
    ax1.set_xlabel(r't (days)')
    ax1.set_ylabel(r'$g$ (-)')
    ax1.set_xscale('log')

    ax2 = fig.add_subplot(122)
    ax2.plot(t/(24*3600), temp, color='k', label=r'$T$')
    ax2.plot(t/(24*3600), temp_conv, color=color(0), label=r'$T_{conv}$')
    ax2.text(0.3, 0.9, '$rmse$ = '+str(np.round(rms, 3))+'$deg$C')
    ax2.set_xlabel(r't (days)')
    ax2.set_ylabel(r'$T$ ($^\circ$C)')
    ax2.legend()
