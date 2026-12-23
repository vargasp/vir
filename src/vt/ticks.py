"""
Number formatting for axis labels: significant-figure rounding, short
readable numbers, and tick labels at multiples of pi (or any number).

Variables
---------
    n_sig        int     number of significant figures
    denominator  int     ticks every number/denominator
    number       float   the unit of the ticks (np.pi by default)
    latex        str     LaTeX symbol for that unit
"""

from math import gcd

import numpy as np
from matplotlib import ticker


def round_sig(x, n_sig):
    """
    Return x rounded to n_sig significant figures.

    Parameters
    ----------
    x : float
        Value to round.
    n_sig : int
        Number of significant figures.

    Returns
    -------
    x_r : float
    """
    if x == 0.0:
        return 0.0
    return round(x, n_sig - int(np.floor(np.log10(abs(x)))) - 1)


def float_to_str(x, n_sig=3):
    """
    Return a short, readable string for a number.

    Parameters
    ----------
    x : float
        Value.
    n_sig : int, optional
        Significant figures kept. Default is 3.

    Returns
    -------
    text : str
        The rounded value in "%g" format; "0" for values that round to 0.
    """
    x = round_sig(x, n_sig)
    if np.isclose(x, 0):
        return "0"
    return f"{x:g}"


def multiple_formatter(denominator=2, number=np.pi, latex=r"\pi"):
    """
    Return a tick formatter that labels values as fractions of a number.

    Parameters
    ----------
    denominator : int, optional
        Largest denominator in the labels. Default is 2.
    number : float, optional
        Unit of the labels. Default is np.pi.
    latex : str, optional
        LaTeX symbol for the unit. Default is r"\\pi".

    Returns
    -------
    format_tick : callable
        format_tick(x, pos) -> str, e.g. "$\\frac{3\\pi}{2}$"; pass it to
        matplotlib.ticker.FuncFormatter.
    """
    def format_tick(x, pos):
        """Label x as a reduced fraction of number."""
        num = int(np.rint(denominator*x/number))
        den = denominator
        common = gcd(num, den)
        num, den = num//common, den//common
        if den == 1:
            if num == 0:
                return r"$0$"
            if num == 1:
                return rf"${latex}$"
            if num == -1:
                return rf"$-{latex}$"
            return rf"${num}{latex}$"
        if num == 1:
            return rf"$\frac{{{latex}}}{{{den}}}$"
        if num == -1:
            return rf"$\frac{{-{latex}}}{{{den}}}$"
        return rf"$\frac{{{num}{latex}}}{{{den}}}$"
    return format_tick


class MultipleTicks:
    """
    Tick locator and formatter at multiples of number/denominator.

    Parameters
    ----------
    denominator : int, optional
        Ticks every number/denominator. Default is 2.
    number : float, optional
        Unit. Default is np.pi.
    latex : str, optional
        LaTeX symbol for the unit. Default is r"\\pi".

    Examples
    --------
    >>> ticks = MultipleTicks(4)
    >>> ax.xaxis.set_major_locator(ticks.locator())
    >>> ax.xaxis.set_major_formatter(ticks.formatter())
    """

    def __init__(self, denominator=2, number=np.pi, latex=r"\pi"):
        self.denominator = denominator
        self.number = number
        self.latex = latex

    def locator(self):
        """Return a MultipleLocator at number/denominator."""
        return ticker.MultipleLocator(self.number/self.denominator)

    def formatter(self):
        """Return a FuncFormatter using multiple_formatter."""
        return ticker.FuncFormatter(
            multiple_formatter(self.denominator, self.number, self.latex))
