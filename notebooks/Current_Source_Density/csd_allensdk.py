# %%
import numpy as np
from allen_ephys.session_utils import get_available_sessions, get_session_ids, import_session

# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_available_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

sessions = sessions[sessions.index.isin(session_ids)] # Keep only rows corresponding to downloaded data
# Exclude any downloaded wild type data
sessions = sessions[~(sessions.genotype.values == 'wt/wt')]
session_ids = session_ids[np.isin(session_ids,sessions.index.values)]

# %%

session_id = session_ids[0]
session = import_session(session_id,data_root=data_path,include_lfp=True)

ch = session.channels
ch_area = ch[ch.structure_acronym == "VISp"]
probe_id = ch_area.probe_id.mode()[0] # select probe with most channels within the structure, if ties select the first one



# %%
from scipy.ndimage.filters import gaussian_filter
import matplotlib.pyplot as plt

csd = session.get_current_source_density(probe_id)
_ = plt.figure(figsize=(10,10))

filtered_csd = gaussian_filter(csd.data, sigma=(5,1))

fig, ax = plt.subplots(figsize=(6, 6))
_ = ax.pcolor(csd["time"], csd["vertical_position"], filtered_csd, vmin=-3e4, vmax=3e4)
_ = ax.set_xlabel("time relative to stimulus onset (s)")
_ = ax.set_ylabel("vertical position (um)")

# %%
# Load LFP data
# Get all channels within the structure and probe
channel_ids = session.channels[(session.channels.probe_id == probe_id)].index.values

# xarray (time, channel), ~1250 Hz
lfp_data = session.get_lfp(probe_id)

fs = session.probes.lfp_sampling_rate[probe_id]

# %%
# Sort channels by vertical position
ch_lfp = ch[np.isin(ch.index.values,lfp_data.channel.values)]
ch_lfp = ch_lfp.sort_values("probe_vertical_position")     # contiguous, ordered along the probe

ch_ids = ch_lfp.index.values
z_um = ch_lfp.probe_vertical_position.values.astype(float)
print(np.unique(np.diff(z_um)))   # should be ~constant (e.g. 40 µm); needed for iCSD

# %%

# Get average LFP across flash presentations

flashes = session.get_stimulus_table("flashes")
onsets = flashes.start_time.values

pre, post = 0.1, 0.25
n_pre, n_post = int(pre * fs), int(post * fs)

t_lfp = lfp_data.time.values

trials = []
for t0 in onsets:
    i = np.searchsorted(t_lfp, t0)
    if i - n_pre < 0 or i + n_post > len(t_lfp):
        continue
    trials.append(lfp_data.isel(time=slice(i - n_pre, i + n_post)).values)  # (time, channel)

avg = np.mean(trials, axis=0)               # (n_time, n_channels), in volts

# %%

from elephant.current_source_density import estimate_csd
import quantities as pq
import neo
#avg_filtered =  gaussian_filter(avg, sigma=(5,1))
sig = neo.AnalogSignal(
    avg, units="V", sampling_rate=fs * pq.Hz, t_start=-pre * pq.s
)
sig.annotate(coordinates=(z_um / 1000.0).reshape(-1, 1) * pq.mm)

conductivity = 0.3 * pq.S / pq.m # Assumed conductivity
csd_elephant = estimate_csd(
    sig,
    method="KCSD1D",
    sigma=conductivity,
    gdx= 0.010 * pq.mm, # 10 um resolution
)


# %%

t_ms = csd_elephant.times.rescale("ms").magnitude
vmax = np.abs(csd_elephant.magnitude).max()
plt.imshow(csd_elephant.magnitude.T, aspect="auto", origin="lower", cmap="bwr_r",
           extent=[t_ms[0], t_ms[-1], z_um.min(), z_um.max()],
           vmin=-vmax, vmax=vmax)
plt.axvline(0, color="k", lw=0.5)
plt.xlabel("Time from flash onset (ms)")
plt.ylabel("Probe vertical position (mm)")
plt.colorbar(label=str(csd_elephant.units.dimensionality))
plt.show()
# %%
_ = plt.figure(figsize=(10,10))

filtered_csd_elephant = gaussian_filter(csd_elephant.magnitude.T, sigma=(5,1))

vmin = -3e4 / np.min(filtered_csd) * np.min(filtered_csd_elephant)
vmax = 3e4 / np.max(filtered_csd) * np.max(filtered_csd_elephant)
fig, ax = plt.subplots(figsize=(6, 6))
_ = ax.pcolor(csd_elephant.times.rescale("ms").magnitude, 1e3*csd_elephant.annotations['x_coords'], filtered_csd_elephant, vmin=vmin, vmax=vmax)
_ = ax.set_xlabel("time relative to stimulus onset (s)")
_ = ax.set_ylabel("vertical position (um)")


# %%
