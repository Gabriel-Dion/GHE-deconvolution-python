import numpy as np
import matplotlib.pyplot as plt


def rmse(x):
    """
    Computes the root-mean-square error of a vector (usually the residual
    between 2 variables).
    :param x: Vector on which to compute the rmse
    :return: Root-mean square error between the 2 entry
    """

    # Computes the root-mean-square error
    return np.sqrt((x**2).mean())


def color(ii):
    """
    User selected color scheme for figures
    :param ii: Sets which color is outputed by the function
    :return c[ii]: A triplet of values specifying the color for a plot
    """
    c = ((30/255, 144/255, 205/255),  # Ligne navy Blue
         (255/255, 140/255, 0),  # Dark Orange
         (50/255, 157/255, 13/255),  # Kinda Forest Green
         (128/255, 0, 128/255),  # Purple
         (205/255, 175/255, 0),  # Gold yellow
         (205/255, 0, 0),  # Medium Red
         (0, 0, 205/255),  # Medium Blue
         (0, 205/255, 0),  # Medium green
         (105/255, 105/255, 105/255))  # DimGrey1
    return c[ii]


def figure_ini(x, *y):
    """
    Matplotlib parameters for a specific figures.
    :param x: Number of the figure in plt.figure(x)
    :param y: (Optional) 2 values seting the size of the figure [cm]
    :return: A matplotlib figure element
    """
    if len(y) == 0:
        y = [8, 6]

    plt.rc('figure', autolayout='True', figsize=[y[0]/2.54, y[1]/2.54])
    plt.rc('font', size=9, family='Serif')
    plt.rc('lines', lw=1.5, markersize=2.0)
    plt.rc('xtick', labelsize=9, bottom=True, top=True, direction='in')
    plt.rc('xtick.minor', visible=True)
    plt.rc('ytick', labelsize=9, left=True, right=True, direction='in')
    plt.rc('ytick.minor', visible=True)
    plt.rc('axes.grid', axis='both', which='both')
    fig = plt.figure(x)
    return fig
