"""
Transient fitting
=================

Fit a single exponential decay convolved with a Gaussian instrument response
to a time-resolved luminescence signal from an AlGaN quantum-well measurement.
"""

# %%
import hyperspy.api as hs
import matplotlib.pyplot as plt

import lumispy as lum
from lumispy.components import ConvGaussExp

# The example ships only the extracted transient. It was obtained by summing
# detector channels from 240 to 260 nm, subtracting a constant estimated from
# the first 0–100 ps, shifting the time axis by -270 ps, discarding the first
# 51 time bins, and scaling the maximum to one.
transient = lum.data.single_exponential_transient()

# %%
# Model the single decay plus a residual constant baseline. The time
# parameters are in ps. The Poisson objective is used here as a fitting
# criterion, not as a noise model for these normalized, corrected data.
model = transient.create_model()
decay = ConvGaussExp(height=1, t0=5, sigma=10, tau=250)
offset = hs.model.components1D.Offset(offset=7e-3)
model.extend([decay, offset])
model.fit(optimizer="Nelder-Mead", loss_function="ML-poisson")

# %%
# Show both the rise and decay on a log intensity scale. Keep the signed
# residual linear to make systematic departures from the model visible.
time_axis = transient.axes_manager.signal_axes[0]
fit = model.as_signal().data
fig, (ax, residual_ax) = plt.subplots(2, 1, sharex=True)
ax.plot(time_axis.axis, transient.data, label="Measurement")
ax.plot(time_axis.axis, fit, label="Fit")
ax.set_yscale("log", nonpositive="mask")
ax.set_ylabel("Normalized intensity")
ax.legend()
residual_ax.plot(time_axis.axis, transient.data - fit)
residual_ax.axhline(0, color="0.5", linestyle="--")
residual_ax.set(xlabel=f"Time ({time_axis.units})", ylabel="Residual")
fig.tight_layout()

print(f"Decay time: {decay.tau.value:.1f} {time_axis.units}")
print(f"Gaussian FWHM: {decay.fwhm:.1f} {time_axis.units}")
