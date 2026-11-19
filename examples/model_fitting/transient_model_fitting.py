"""
Transient fitting
=================

This example fits a time-resolved InGaN luminescence signal using
:class:`~lumispy.components.ConvGaussExp`, an exponential decay convolved
with a Gaussian instrument response.
"""

# %%
import lumispy as lum
from lumispy.components import ConvGaussExp

# Load the transient map and average the navigation positions.
s = lum.data.ingan_transient_map()

transient = s.mean()
transient.plot()

# %%
# Create a model with a single Gaussian-convolved exponential decay.
model = transient.create_model()
decay = ConvGaussExp(height=450, t0=2.64, sigma=0.035, tau=0.10)
model.append(decay)

# %%
# Set the parameter bounds for the time axis in ns.
decay.height.bmin = 0.0
decay.t0.bmin = 2.55
decay.t0.bmax = 2.75
decay.sigma.bmin = 0.005
decay.sigma.bmax = 0.15
decay.tau.bmin = 0.005
decay.tau.bmax = 0.5

# %%
# Fit the transient and plot the result.
model.fit(bounded=True)
model.plot()

print(f"Decay time: {decay.tau.value:.3f} ns")
print(f"Gaussian FWHM: {decay.fwhm:.3f} ns")

# sphinx_gallery_start_ignore
# sphinx_gallery_thumbnail_number = 2
# sphinx_gallery_end_ignore
