"""
Model population transfer between two emission bands
====================================================

The two emission bands in this Ga(As,Sb) streak image overlap in energy.
Use the earlier, higher-energy emission to constrain a model in which a
decaying precursor feeds the lower-energy emitting state.
"""

# %%
import hyperspy.api as hs
import matplotlib.pyplot as plt

import lumispy as lum
from lumispy.components import ConvGaussExp, SequentialDecay

streak = lum.data.gaassb_streak_image()
streak.plot()

# %%
# Resolve the bands in the time-averaged spectrum. Allow each Gaussian
# centre to vary around its peak and both widths to follow the data.
spectra = streak.to_eV(inplace=False).time2nav()
mean_model = spectra.mean().create_model()
for centre in (1.395, 1.422):
    peak = hs.model.components1D.Gaussian(centre=centre, sigma=0.015)
    peak.centre.bmin, peak.centre.bmax = centre - 0.009, centre + 0.009
    peak.sigma.bmin, peak.sigma.bmax = 0.006, 0.024
    peak.A.bmin = 0
    mean_model.append(peak)
mean_model.fit(bounded=True)
mean_model.plot(plot_components=True)

# %%
# Hold both spectral profiles fixed and fit their areas at each time delay.
# Normalize each area trace to its own maximum to compare the time profiles.
bands = spectra.create_model()
for fitted in mean_model:
    peak = hs.model.components1D.Gaussian(
        centre=fitted.centre.value, sigma=fitted.sigma.value
    )
    peak.centre.free = peak.sigma.free = False
    bands.append(peak)
bands.multifit(optimizer="lstsq")
low, high = (peak.A.as_signal() for peak in bands)
low = low / low.data.max()
high = high / high.data.max()

# %%
# Fit the precursor trace first. Use its onset, instrument width and decay
# time in the second fit. This assigns the feeding lifetime independently
# of the lower-energy trace, whose shape is symmetric in the two lifetimes.
donor_model = high.create_model()
donor = ConvGaussExp(height=1.3, t0=20, sigma=10, tau=60)
donor.sigma.bmin, donor.sigma.bmax = 1, 40
donor.tau.bmin = 4
donor_model.append(donor)
donor_model.fit(bounded=True)

receiver_model = low.create_model()
receiver = SequentialDecay(
    area=100,
    t0=donor.t0.value,
    sigma=donor.sigma.value,
    tau_feed=donor.tau.value,
    tau_decay=40,
)
receiver.t0.free = receiver.sigma.free = receiver.tau_feed.free = False
receiver_model.append(receiver)
receiver_model.fit(bounded=True)

# %%
# Compare the prompt and delayed emission. The transfer model assumes that
# the lower-energy state is initially empty. Deviations also depend on how
# well the two fixed spectral profiles separate the overlapping bands.
time = high.axes_manager.signal_axes[0].axis
fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, layout="constrained")
for ax, trace, component, label in zip(
    axes, (high, low), (donor, receiver), ("Higher-energy band", "Lower-energy band")
):
    ax.plot(time, trace.data, ".", color="0.5", label=label)
    ax.plot(time, component.function(time), label=component.__class__.__name__)
    ax.set_ylabel("Normalized intensity")
    ax.legend()
axes[-1].set_xlabel("Time delay (ps)")

# sphinx_gallery_thumbnail_number = 3
