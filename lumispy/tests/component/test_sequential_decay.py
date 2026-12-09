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

import hyperspy.api as hs
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from lumispy.components import SequentialDecay


@pytest.mark.parametrize("lifetimes", [(2.0, 5.0), (3.0, 3.0), (3.0, 3.000001)])
def test_against_numerical_convolution(lifetimes):
    first, second = lifetimes
    component = SequentialDecay(
        area=2, t0=1, sigma=0.8, tau_feed=first, tau_decay=second
    )

    def rate(t):
        if first == second:
            return t * np.exp(-t / first) / first**2
        return (
            np.exp(-t / second)
            * -np.expm1(t * (first - second) / (first * second))
            / (second - first)
        )

    times = np.array([-1, 1, 3, 5, 15])
    expected = [
        quad(
            lambda t, delay=x: 2 * rate(t) * norm.pdf(delay - t, loc=1, scale=0.8),
            0,
            np.inf,
        )[0]
        for x in times
    ]
    np.testing.assert_allclose(component.function(times), expected, rtol=2e-8)
    component.tau_feed.value, component.tau_decay.value = second, first
    np.testing.assert_allclose(component.function(times), expected, rtol=2e-8)


def test_short_lifetimes_and_normalization():
    component = SequentialDecay(area=3, t0=2, sigma=0.5, tau_feed=1e-8, tau_decay=1e-8)
    times = np.linspace(-4, 8, 1201)
    np.testing.assert_allclose(
        component.function(times), 3 * norm.pdf(times, 2, 0.5), atol=1e-7
    )
    assert np.sum(component.function(times)) * 0.01 == pytest.approx(3)


def test_as_signal_without_navigation():
    signal = hs.signals.Signal1D(np.zeros(50))
    component = SequentialDecay()
    model = signal.create_model()
    model.append(component)
    model.assign_current_values_to_all()
    np.testing.assert_allclose(
        model.as_signal().data, component.function(np.arange(50))
    )


def test_fit_and_restore_on_navigation_map(tmp_path):
    times = np.arange(240)
    source = SequentialDecay(area=50, t0=20, sigma=4, tau_feed=18, tau_decay=40)
    trace = source.function(times)
    signal = hs.signals.Signal1D(np.stack([trace, 2 * trace]))
    model = signal.create_model()
    fitted = SequentialDecay(area=45, t0=19, sigma=3, tau_feed=18, tau_decay=35)
    fitted.tau_feed.free = False
    model.append(fitted)
    model.multifit(bounded=True)
    np.testing.assert_allclose(fitted.tau_decay.map["values"], 40, rtol=1e-6)
    np.testing.assert_allclose(fitted.area.map["values"], [50, 100], rtol=1e-6)
    model.store("transfer")
    path = tmp_path / "model.hspy"
    signal.save(path)
    restored = hs.load(path).models.restore("transfer")
    assert isinstance(restored[0], SequentialDecay)
    np.testing.assert_allclose(restored.as_signal().data, signal.data, atol=1e-7)
