import numpy as np


def conv_fft(x, y):
    """
    Perform a stationary convolution with fft and ifft with 2xn -1zero padding
    to avoid circular convolution.
    :param x: First parameter to convolve
    :param y: Second parameter to convolve
    :return: Convolution results of the two input vectors
    """

    # Initial data
    n = len(x)  # Data length

    # Convolution
    conv = np.real(np.fft.ifft(np.fft.fft(x, 2*n-1)*np.fft.fft(y, 2*n-1)))

    return conv[:n]


def ns_conv_fft(t, heat, flow, bleed, g, g_ord):
    """
    Function that performs a non-stationary convolution using successive flux
    approach and a fast fourier transform. It is a bit less precise than the
    initial formulation of the NSConv, but around 250x time faster.
    :param t: Time vector [nx1] (s)
    :param heat: Heating power vector [nx1] (W or kW)
    :param flow: Circulating flow rate [nx1] (m^3/s)
    :param bleed: Bleed rate (if applicable) [nx1] (m^3/s)
    :param g: Cell array of transfer function {ngx1} (degC)
    :param g_ord: Vector calling the appropriate transfer function [nix1] (-)
    :return TConv: Convolved temperature vector [nx1] (degC)
    References:
    1. Nguyen A, Pasquier P. A successive flux estimation method for rapid
    g-function construction of small to large-scale ground heat exchanger.
    Renewable Energy. mars 2021;165:359‑68.
    2. Beaudry G, Pasquier P, Marcotte D. A fast convolution-based method to
    simulate time-varying flow rates in closed-loop and standing column well
    ground heat exchangers. Renewable Energy. août 2021;174:55‑72.
    Author: Alain Nguyen & Gabrielle Beaudry (modified by Gabriel Dion)
    Date: 02-2023
    """
    # todo: confirm if it works
    # Initial parameters
    state = np.where(np.diff(flow) != 0 | np.diff(bleed) != 0) - 2
    nt = len(t)
    nm = len(state)

    # Input function
    mu = np.diff([0, state, nt])
    heat_c = np.split(heat, mu.cumsum()[:-1])
    heat_block = np.block(heat_c)
    f_state = np.vstack((heat_block[0, :], np.diff(heat_block, axis=0)))

    # Main fft
    pad0 = 2 * nt - 1
    hh = np.zeros((nt, nm + 1))
    for ii in range(len(g)):
        indt = np.where(g_ord == ii)[0]
        h0 = np.fft.ifft(np.fft.fft(g[ii], pad0) * np.fft.fft(f_state[:,
                                                              indt], pad0))
        hh[:, indt] = h0[:nt, :]
    hh = hh[:nt, :]

    return np.sum(hh, axis=1)
