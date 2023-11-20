import numpy as np


def conv_fct(x, y):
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
