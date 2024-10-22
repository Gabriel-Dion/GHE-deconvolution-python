import numpy as np
import math

def next_power_of_2(n):
    return 2 ** math.ceil(math.log2(2*n))

# Try with PyFFTW

def conv_fct(x, y):
    """
    Perform a stationary convolution with fft and ifft with 2xn -1zero padding
    to avoid circular convolution.
    :param x: First parameter to convolve
    :param y: Second parameter to convolve
    :return: Convolution results of the two input vectors
    """

    nb = len(x)  # Data length

    # Convolution
    conv = np.fft.ifft(np.fft.fft(x, n=next_power_of_2(nb))*np.fft.fft(y, n=next_power_of_2(nb)))

    return conv.real[:nb]
