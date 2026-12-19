# -*- coding: utf-8 -*-
# Copyright 2019-2025 The LumiSpy developers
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

import lumispy as lum


def test_asymmetric_peak_map():
    s = lum.data.asymmetric_peak_map()
    assert isinstance(s, lum.signals.CLSpectrum)
    assert s.axes_manager.navigation_dimension == 2
    assert s._signal_type == "CL"


def test_ingan_hyperspectral_map():
    s = lum.data.ingan_hyperspectral_map()
    assert s.data.shape == (20, 20, 334)
    assert s.axes_manager.signal_axes[0].units == "nm"
    assert isinstance(s, lum.signals.CLSpectrum)
    assert s.axes_manager.navigation_dimension == 2
    assert s._signal_type == "CL"


def test_nanoparticles():
    s = lum.data.nanoparticles()
    assert isinstance(s, lum.signals.CLSEMSpectrum)
    assert s.axes_manager.navigation_dimension == 2
    assert s._signal_type == "CL_SEM"


def test_gaassb_streak_image():
    streak = lum.data.gaassb_streak_image()
    assert isinstance(streak, lum.signals.LumiTransientSpectrum)
    assert streak.data.shape == (269, 672)
    assert [a.units for a in streak.axes_manager.signal_axes] == ["nm", "ps"]


def test_single_exponential_transient():
    transient = lum.data.single_exponential_transient()
    assert isinstance(transient, lum.signals.LumiTransient)
    assert transient.axes_manager.navigation_dimension == 0
    assert transient.axes_manager.signal_dimension == 1
    assert transient.data.shape == (457,)
    axis = transient.axes_manager.signal_axes[0]
    assert axis.units == "ps"
    np.testing.assert_allclose(axis.axis[[0, -1]], [-140.01, 978.62], atol=0.01)
    assert np.all(np.isfinite(transient.data))
    assert np.min(transient.data) > 0
    assert np.max(transient.data) == 1
