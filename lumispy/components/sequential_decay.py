# Copyright 2019-2026 The LumiSpy developers
#
# This file is part of LumiSpy.
#
# LumiSpy is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the license, or
# (at your option) any later version.
#
# LumiSpy is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with LumiSpy. If not, see <https://www.gnu.org/licenses/#GPL>.

import numpy as np
from hyperspy.component import Component
from scipy.special import erfcx, ndtr


def _broadened_decay(delay, sigma, tau):
    """Gaussian convolution of a causal, unit-height exponential."""
    delay, sigma, tau = np.broadcast_arrays(delay, sigma, tau)
    u = delay / sigma
    ratio = sigma / tau
    z = ratio - u
    # In the early tail the exponential can overflow before multiplying by
    # the small normal probability. Use the scaled complementary error function.
    early = z >= 0
    values = np.empty(z.shape)
    values[early] = 0.5 * np.exp(-0.5 * u[early] ** 2) * erfcx(z[early] / np.sqrt(2))
    values[~early] = np.exp(ratio[~early] * (0.5 * ratio[~early] - u[~early])) * ndtr(
        -z[~early]
    )
    return values


def _profile(x, area, t0, sigma, tau_feed, tau_decay):
    delay, sigma, feed, decay = np.broadcast_arrays(x - t0, sigma, tau_feed, tau_decay)
    # The derivative at the midpoint is the limit of the divided difference.
    close = np.abs(decay - feed) <= 1e-5 * (decay + feed) / 2
    density = np.empty(delay.shape)
    d, s = delay[~close], sigma[~close]
    density[~close] = (
        _broadened_decay(d, s, decay[~close]) - _broadened_decay(d, s, feed[~close])
    ) / (decay[~close] - feed[~close])

    d, s = delay[close], sigma[close]
    tau = (decay[close] + feed[close]) / 2
    z = s / tau - d / s
    gaussian = np.exp(-0.5 * (d / s) ** 2) / np.sqrt(2 * np.pi)
    derivative = gaussian - z * _broadened_decay(d, s, tau)
    # Avoid cancellation in the derivative for very short lifetimes.
    tail = z > 100
    inv_z2 = 1 / z[tail] ** 2
    derivative[tail] = gaussian[tail] * inv_z2 * (1 - 3 * inv_z2 + 15 * inv_z2**2)
    density[close] = s * derivative / tau**2
    return area * density


class SequentialDecay(Component):
    r"""Emission from a state populated by the first-order decay of a precursor.

    For unit transfer efficiency and instantaneous excitation of the precursor,
    the emitting state's normalized photon rate at delay :math:`u=t-t_0>0` is

    .. math::

        I(u) = \frac{A}{\tau_d-\tau_f}
        \left(e^{-u/\tau_d}-e^{-u/\tau_f}\right).

    The rate is zero before excitation. The component convolves it with a
    unit-area Gaussian instrument response of standard deviation ``sigma``.
    Equal time constants give the causal limit :math:`A u e^{-u/\tau}/\tau^2`
    before convolution. Interchanging the time constants gives the same curve.
    An independent measurement of the precursor helps distinguish the two rates.

    Parameters
    ----------
    area : float
        Time-integrated intensity of the emitting state.
    t0 : float
        Excitation time.
    sigma : float
        Standard deviation of the Gaussian instrument response.
    tau_feed : float
        Lifetime of the precursor that feeds the emitting state.
    tau_decay : float
        Lifetime of the emitting state. All times use the signal axis units.
    """

    def __init__(self, area=1.0, t0=0.0, sigma=10.0, tau_feed=30.0, tau_decay=100.0):
        super().__init__(["area", "t0", "sigma", "tau_feed", "tau_decay"], ["area"])
        self._id_name = "eb9c4c58-b518-49d5-9154-276870722591"
        self.name = "SequentialDecay"
        self._position = self.t0
        self.convolved = False
        self.area.value, self.area.bmin = area, 0.0
        self.t0.value = t0
        for parameter, value in (
            (self.sigma, sigma),
            (self.tau_feed, tau_feed),
            (self.tau_decay, tau_decay),
        ):
            parameter.value = value
            parameter.bmin = 1e-12

    def function(self, x):
        """Evaluate the broadened emission at the current parameter values."""
        return _profile(
            np.asarray(x), *(parameter.value for parameter in self.parameters)
        )

    def function_nd(self, x, parameters_values=None):
        """Evaluate the component on the navigation parameter maps."""
        if not self._is_navigation_multidimensional:
            return self.function(x)
        if parameters_values is None:
            parameters_values = [
                parameter.map["values"] for parameter in self.parameters
            ]
        values = [np.asarray(value)[..., None] for value in parameters_values]
        return _profile(np.asarray(x), *values)
