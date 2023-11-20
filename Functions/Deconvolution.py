import numpy as np
import scipy as sc
from scipy.optimize import minimize
from scipy.interpolate import pchip_interpolate as pchip
import matplotlib.pyplot as plt
from time import perf_counter

from Functions.Convolution import conv_fct
from Functions.Utilitaries import rmse, figure_ini, color


def deconv_fct(t, f, temp, n_nodes=35, tol=1e-4, c=2, fig_g0=False, fig_g=False):
    """
    Optimization algorithm to perform deconvolution on the experimental data
    extracted from a TRT to recover a short-term g-function (STgF).The
    function computes the estimated STgF and the estimated convolved
    temperature variations.

    :param t: Time vector starting at 0, with constant time step (see [1]) [s]
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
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
        nodes: Nodes' position on the time array [-]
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

    # 0 - Data validation and initialization
    tic = perf_counter()  # Start timer
    t, f, temp = data_validation(t, f, temp)

    # 1 - Initial parameters
    n = len(t)  # Total number of time step
    idall = np.arange(n)  # Numbered time step signal

    # 2 - Define nodes positions
    nodes = set_nodes(n, n_nodes)

    # 3 - Compute the initial solution
    g0_full = deconv0(idall, f, temp)
    g0 = g0_full[nodes]

    # 4 - Weights for the multi-objective function
    w = set_weight(g0_full, f, temp)  # Set weigths to 70, 15 and 15 %.
    w_array = np.concatenate((5*np.ones(round(n * 0.05)), 1*np.ones(round(n*0.95))))[:n]

    # 5 - Set linear inequality constraints and bounds
    bnds = ((0, None),)*n_nodes  # Lower bound: 0 for positivity constraint

    if c == 1 or c == 2:  # Positivity and/or negative second derivative
        a, b = constraints(t, nodes, c)
        const = ({'type': 'ineq', 'fun': lambda x: a@x-b})
    elif c == 0:  # No constraint
        const = []
    else:
        raise AttributeError('Parameter "c" must have a value of 0, 1 or 2.')

    # Note: Usually, the 2 constraints are best, but if bad results occurs after deconvolution, try with one
    # constraint and no constraint in last resort.

    # 6 - Set optimizer parameters
    # opts_SLSQP = {'ftol': tol, 'eps': 1e-10, 'disp': True, 'maxiter': 1000}
    opts_trust = {'gtol': tol, 'xtol': 1e-6, 'barrier_tol': 0, 'disp': True, 'maxiter': 1000}

    # 7 - Perform main minimization
    g_opt = minimize(obj_fun, g0, (nodes, idall, f, temp, w, w_array), method='trust-constr',
                     bounds=bnds, constraints=const, options=opts_trust)

    # 8 - Final interpolation and convolution
    g = pchip(nodes, g_opt.x, idall)                    # Interpolation
    temp_conv = conv_fct(f, g)                          # Convolution
    toc = perf_counter()

    # 9 - Plot figures
    if fig_g0:  # Show a figure with the initial result
        show_results(1, t, nodes, g0_full, temp, conv_fct(f, g0_full))

    if fig_g:  # Show a figure with the final temperatures
        show_results(2, t, nodes, g, temp, temp_conv)

    if fig_g0 or fig_g:
        plt.show()

    # 10 - Output variables
    time_dec = toc - tic
    print('Total deconvolution time:', np.around(time_dec, decimals=2), '[s]')

    return g, temp_conv, nodes, g_opt, time_dec


def obj_fun(g_iter, nodes, idall, f, temp, w, w_array):
    """
    Multi-objective function for the minimization of the stationary deconvolution.
    :param g_iter: Noded transfer function to be optimized [-]
    :param nodes: The nodes defined on the transfer function [-]
    :param idall: Numerized time vector [-]
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :param w: Weights for each term of the objective function [-]
    :param w_array: Array vector for the temperature term in the objective function [-]
    :return sum(e): Multi-objective function value to minimize [-]
    """

    # 1 - Interpolation and derivate
    g_int = pchip(nodes, g_iter, idall)

    dg_int = np.diff(g_int)
    ddg_int = np.diff(g_int, n=2)

    # 2 - Convolved temperatures
    temp_conv = conv_fct(f, g_int)

    # 3 - Objective function with weights
    e = np.zeros(3)
    e[0] = w[0]*rmse(w_array*(temp_conv - temp))
    e[1] = w[1]*rmse(dg_int)
    e[2] = w[2]*rmse(ddg_int)

    # 4 - Global value of the multi-objective function
    return np.sum(e)


def set_nodes(n, n_nodes):
    """
    Function that sets the nodes' logarithmic position on the transfer function based on the provided value.
    :param n: Total number of data in the input vectors [-]
    :param n_nodes: Provided number of nodes desired on the transfer function
    :return nodes: The nodes defined on the transfer function [-]
    """

    n_tmp = n_nodes - 1
    while True:
        nodes = (np.unique(np.trunc(np.geomspace(1, n, num=n_tmp))) - 1).astype(int)
        n_set = len(nodes)

        if n_nodes == n_set:
            break
        else:
            n_tmp += 1
    return nodes


def deconv0(idall, f, temp):
    """
    Function that use an exponential integral to generate a first approximation of the transfer function used in
    stationary convolution.
    :param idall: Numerized time vector [-]
    :param f: Incremental temperature function [degC]
    :param temp: Experimental temperature variation (T_exp = T_out-T_0) [degC]
    :return g0full: Initial guess of the transfer function [-]
    """

    # 1 - Define objective function
    def obj_fun0(x, t, inc, temperature):
        return rmse(conv_fct(inc, x[0] * sc.special.expi(-x[1] / (t + 1))) -
                    temperature)

    # 2 - Perform the optimization on 2 parameters
    x0 = np.array([1., 1.])
    x_opt = minimize(obj_fun0, x0, (idall, f, temp), method='Nelder-Mead')

    # 3 - Compute the g0 using fitted parameters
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
    w0 = np.array([0.7, 0.15, 0.15])

    # 1 - Compute the initial transfer function derivatives
    dg = np.diff(g0_full)
    ddg = np.diff(g0_full, n=2)

    # 2 - Convolved temperatures
    temp_conv = conv_fct(f, g0_full)

    # 3 - Objective function with weights
    e = np.zeros(3)
    e[0] = rmse(temp_conv-temp)
    e[1] = rmse(dg)
    e[2] = rmse(ddg)

    # 4 - Set the objective function weights

    proportion_ini = np.array(e/np.sum(e))
    return w0/proportion_ini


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
    a1 = sc.sparse.diags([-np.ones(n), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    b1 = np.zeros(n - 1)

    # 2 - Second constraint: negative second derivative on the last section
    # 2.1 - Find time at around 3h of TRT
    if np.max(t) >= 3600 * 3:
        nodes_c2 = np.argmin(np.abs(3600 * 3 - t[nodes]))  # Find at around 3h of TRT
    else:
        nodes_c2 = 0

    # 2.2 - Construct the second derivative a2 and b2
    a2 = np.zeros((n - 2 - nodes_c2, n))
    for kk in range(n - 2 - nodes_c2):
        c = (nodes[nodes_c2 + kk + 2] - nodes[nodes_c2 + kk + 1]) / (nodes[nodes_c2 + kk + 1] - nodes[nodes_c2 + kk])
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


def data_validation(t, f, temp):
    if not isinstance(t, np.ndarray):
        t = np.array(t)
    if not isinstance(f, np.ndarray):
        f = np.array(f)
    if not isinstance(temp, np.ndarray):
        temp = np.array(temp)

    if len(t) != len(f) or len(t) != len(temp):
        raise ValueError("Inputs must have the same length.")
    return t, f, temp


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

    rms = rmse(temp_conv - temp)
    dg = np.diff(np.concatenate((np.array([0]), g)))

    fig = figure_ini(fig_number, 17, 10)

    ax1 = fig.add_subplot(211)
    ax1.plot(t/(24*3600), g, color='k', label=r'$\hat{g}$', ls='-', markevery=nodes, marker='o', markersize=5,
             fillstyle='none')
    ax1.set_xlabel(r't (days)')
    ax1.set_ylabel(r'$\hat{g}$ (-)')
    ax1.set_xscale('log')
    ax2 = ax1.twinx()
    ax2.plot(t/(24*3600), dg, color='k', label=r'$\hat{g}^{\prime}$', ls='--')
    ax2.set_ylabel(r'$\hat{g}^{\prime}$ (-)')
    ax2.set_yscale('log')
    li1, la1 = ax1.get_legend_handles_labels()
    li2, la2 = ax2.get_legend_handles_labels()
    ax2.legend(li1+li2, la1+la2, loc=0)

    ax3 = fig.add_subplot(212)
    ax3.plot(t/(24*3600), temp, color='k', label='Experimental')
    ax3.plot(t/(24*3600), temp_conv, color=color(0), label='Convolved')
    ax3.text(0.3, 0.9, '$rmse$ = ' + str(np.round(rms, 3)) + r'$^\circ$C')
    ax3.set_xlabel(r't (days)')
    ax3.set_ylabel(r'$T_{out}-T_0$ ($^\circ$C)')
    ax3.legend(loc=0)
