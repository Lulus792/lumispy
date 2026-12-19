# -*- coding: utf-8 -*-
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

import lumispy as lum
from lumispy.components import ConvGaussExp


def test_single_exponential_transient_fit():
    transient = lum.data.single_exponential_transient()
    model = transient.create_model()
    decay = ConvGaussExp(height=1, t0=5, sigma=10, tau=250)
    offset = hs.model.components1D.Offset(offset=7e-3)
    model.extend([decay, offset])
    result = model.fit(
        optimizer="Nelder-Mead", loss_function="ML-poisson", return_info=True
    )

    assert result.success, result.message
    assert 220 < decay.tau.value < 320
    assert 8 < decay.sigma.value < 20
    residual = transient.data - model.as_signal().data
    assert np.sqrt(np.mean(residual**2)) < 0.05
