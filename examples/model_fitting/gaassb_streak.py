"""
Fit two exponential decays to a streak image
============================================

Fit the wavelength-integrated emission of a Ga(As,Sb) nanowire with
two exponential decays convolved with a common Gaussian instrument response.
Then separate the two emission bands and fit each decay individually.
"""

# %%
import hyperspy.api as hs
import numpy as np

import matplotlib.pyplot as plt

import lumispy as lum
from lumispy.components import ConvGaussExp, ConvGaussTwoExp

streak = lum.data.gaassb_streak_image()
streak.plot()

# %%
# Use wavelength as the navigation axis. Each wavelength now selects a
# time trace. Compare three detector channels across the emission band.
traces = streak.spec2nav()
wavelengths = (870.0, 880.0, 890.0)
ax = hs.plot.plot_spectra(
    [traces.inav[wavelength] for wavelength in wavelengths],
    style="overlap",
    legend=[f"{wavelength:.0f} nm" for wavelength in wavelengths],
)
ax.set_yscale("log")
ax.set_title("Emission at selected wavelengths")

# %%
# Integrate all wavelength channels at each time delay. Divide the resulting
# trace by its maximum so that the peak intensity is one.
total = traces.integrate1D(axis=traces.axes_manager.navigation_axes[0])
total = total / total.data.max()
total.metadata.General.title = "Wavelength-integrated emission"
total.metadata.Signal.quantity = "Normalized intensity"
total.plot(norm="log")

# %%
# Fit both amplitudes and decay times with a shared onset and response width.
# The weak, slow contribution changes little over the recorded time window,
# so its lifetime is poorly constrained.
model = total.create_model()
decays = ConvGaussTwoExp(height1=1.2, height2=0.05, t0=20, sigma=10, tau1=55, tau2=180)
decays.t0.bmin, decays.t0.bmax = -10, 60
decays.sigma.bmin, decays.sigma.bmax = 1, 30
model.append(decays)
model.fit(bounded=True)

# Compare the decay on a log intensity scale. Keep the signed residual linear.
time_axis = total.axes_manager.signal_axes[0]
fit = model.as_signal().data
fig, (ax, residual_ax) = plt.subplots(2, 1, sharex=True)
ax.plot(time_axis.axis, total.data, label="Measurement")
ax.plot(time_axis.axis, fit, label="Fit")
ax.set_yscale("log", nonpositive="mask")
ax.set_ylabel("Normalized intensity")
ax.legend()
residual_ax.plot(time_axis.axis, total.data - fit)
residual_ax.axhline(0, color="0.5", linestyle="--")
residual_ax.set(xlabel=f"Time ({time_axis.units})", ylabel="Residual")
fig.tight_layout()

# %%
# Resolve the two emission bands before fitting their decays
# ----------------------------------------------------------
# The fit above separates time components in the total emission, but does
# not assign them to specific emission bands. Alternatively, separate the
# overlapping bands in each spectrum and follow each peak area over time,
# as in the `CLEBIC workshop notebook
# <https://github.com/LumiSpy/lumispy-demos/blob/main/Workshops/250410_CLEBIC_HyperSpy-LumiSpy.ipynb>`_.
# Work on a copy: the wavelength-domain analysis above is unchanged.
spectra = streak.to_eV(inplace=False).time2nav()
delay_axis = spectra.axes_manager.navigation_axes[0]
energy_axis = spectra.axes_manager.signal_axes[0]
spectral_model = spectra.create_model()
low = hs.model.components1D.Gaussian(centre=1.394, sigma=0.012)
high = hs.model.components1D.Gaussian(centre=1.423, sigma=0.012)
spectral_model.extend([low, high])
low.centre.bmin, low.centre.bmax = 1.390, 1.400
high.centre.bmin, high.centre.bmax = 1.410, float(energy_axis.axis.max())
for peak in (low, high):
    peak.A.bmin = 0.0
    peak.sigma.bmin, peak.sigma.bmax = 0.001, 0.040

# Fit each frame independently. An explicit loop retains the optimizer
# status for every frame; a stored area alone does not establish convergence.
success = np.zeros(delay_axis.size, dtype=bool)
near_bound = np.zeros(delay_axis.size, dtype=bool)
for i in range(delay_axis.size):
    spectra.axes_manager.indices = (i,)
    for peak, centre in ((low, 1.394), (high, 1.423)):
        peak.centre.value = centre
        peak.sigma.value = 0.012
        # Estimate area from the local spectral height on the converted axis.
        channel = np.argmin(np.abs(energy_axis.axis - centre))
        height = max(float(spectra.data[i, channel]), 1.0)
        peak.A.value = height * peak.sigma.value * np.sqrt(2 * np.pi)
    result = spectral_model.fit(optimizer="trf", bounded=True, return_info=True)
    success[i] = result.success and np.all(np.isfinite(result.x))
    near_bound[i] = success[i] and np.any(result.active_mask)

if not np.any(success):
    raise RuntimeError("No spectral fits converged.")

print(f"Spectral fits converged: {success.sum()}/{success.size}")
print(f"Converged fits with a parameter at a bound: {near_bound.sum()}")

# Plot the successful spectrum with the highest summed intensity. Label it
# with the calibrated delay, rather than the array index.
representative = np.argmax(np.where(success, spectra.data.sum(axis=1), -np.inf))
fig, ax = plt.subplots()
ax.plot(energy_axis.axis, spectra.data[representative], label="Measurement")
ax.plot(
    energy_axis.axis,
    spectral_model.as_signal().data[representative],
    label="Two-Gaussian fit",
)
bands = (
    (low, "Lower-energy band", "tab:purple"),
    (high, "Higher-energy band", "tab:green"),
)
for peak, label, colour in bands:
    curve = spectral_model.as_signal(component_list=[peak]).data[representative]
    ax.plot(energy_axis.axis, curve, "--", color=colour, label=label)
ax.set(
    xlabel=f"Energy ({energy_axis.units})",
    ylabel="Spectral intensity (a.u.)",
    title=f"Spectrum at {delay_axis.axis[representative]:.1f} {delay_axis.units}",
)
ax.legend()
fig.tight_layout()

# %%
# A is the Gaussian area, not the peak height. Each area map becomes a
# transient on the original time axis. Fit without uncertainty weights:
# the spectral fit's local area errors are not used as a noise model here.
# Exclude failed fits without removing their time coordinates.
# Bound hits are reported, not automatically treated as failed fits.
fig, (ax, residual_ax) = plt.subplots(2, 1, sharex=True)
for peak, label, colour in bands:
    area = peak.A.as_signal()
    time = area.axes_manager.signal_axes[0]
    valid = success & np.isfinite(area.data)
    if not np.any(valid) or np.max(area.data[valid]) <= 0:
        raise RuntimeError(f"No positive peak area for {label.lower()}.")
    normalized = np.where(valid, area.data / np.max(area.data[valid]), np.nan)
    transient = hs.signals.Signal1D(normalized, axes=[time.get_axis_dictionary()])
    model = transient.create_model()
    decay = ConvGaussExp(height=1.0, t0=20, sigma=10, tau=70)
    decay.height.bmin = 0.0
    decay.t0.bmin, decay.t0.bmax = -10, 60
    decay.sigma.bmin, decay.sigma.bmax = 1, 30
    decay.tau.bmin, decay.tau.bmax = 1, 500
    model.append(decay)
    model.set_signal_range_from_mask(valid)
    fit_result = model.fit(optimizer="trf", bounded=True, return_info=True)
    if not fit_result.success:
        raise RuntimeError(f"{label} decay fit failed: {fit_result.message}")
    fitted = decay.function(time.axis)
    print(f"{label}: effective decay time {decay.tau.value:.1f} {time.units}")
    if np.any(fit_result.active_mask):
        print(f"{label}: a decay-fit parameter reached its bound.")
    ax.plot(time.axis, normalized, ".", color=colour, alpha=0.55, label=label)
    ax.plot(time.axis, fitted, color=colour)
    residual_ax.plot(time.axis, normalized - fitted, color=colour)

ax.set_yscale("log", nonpositive="mask")
ax.set_ylabel("Normalized peak area")
ax.legend()
residual_ax.axhline(0, color="0.5", linestyle="--")
residual_ax.set(xlabel=f"Time ({time.units})", ylabel="Residual")
fig.tight_layout()

# The two lifetimes describe the spectrally separated bands, rather than
# the time components of the integrated fit. They are effective lifetimes;
# freely fitted Gaussian widths are not independent measurements of the IRF.

# sphinx_gallery_start_ignore
# sphinx_gallery_thumbnail_number = 4
# sphinx_gallery_end_ignore
