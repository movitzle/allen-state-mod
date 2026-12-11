# %%
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_available_areas, get_lfp, get_envelopes
import os, h5py
import matplotlib.pyplot as plt
from allensdk.brain_observatory.ecephys.visualization import raster_plot
# %%
params = {
"win_s": 0.5,
"BANDS": {"ltheta": (2, 6), "htheta": (3, 8), "wide_theta": (2,8), "beta": (10, 30), "lgamma": (30, 50), "hgamma": (50, 80)},
"stimnames": ["spontaneous","natural","gratings"] 
}

data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

# %%
session_id = session_ids[0]
session = import_session(session_id,data_root=data_path,include_lfp=True)
area_acronyms = get_available_areas(session,session_id,data_path)
stim = session.stimulus_presentations

units = session.units
visp_units = units[units["structure_acronym"] == "VISp"]

vis_units = units[units["structure_acronym"].str.contains("VIS")]

# %%
stimname = 'spontaneous'
### Get stimulus presentation information
if stimname == 'gratings':
    g = stim[stim.stimulus_name == "drifting_gratings_75_repeats"]
    g = g[g.orientation != "null"]
    dur = (g.stop_time - g.start_time).median()
elif stimname == 'spontaneous':
    g = stim[stim.stimulus_name == "spontaneous"]
    g = g[g.duration == np.max(g.duration.values)]
    dur = (g.stop_time - g.start_time).median()
elif stimname == 'natural':
    g = stim[stim.stimulus_name == "natural_movie_one_more_repeats"]
    g = g[g["frame"] == 0] # Select only start of each movie repeat as presentation id
    dur = 30 # each movie repeat is 30 s long

### Get bin edges aligned to stim. onset
bin_edges = np.arange(dur//params["win_s"] + 1)*params["win_s"]

# %%
stored_data_path = './processed_data/behavior_activity/'
with h5py.File(stored_data_path + f"session_id_{session_id}.h5", "r") as f:
    stimgrp = f[stimname]
    
    win_s = f.attrs["win_s"]
    speed = stimgrp["speed"][:]#.squeeze()
    

    session_areas = [key for key in list(stimgrp.keys()) if not key == "speed"]
    htheta = {}
    ltheta = {}
    for area in session_areas:
        str_group = stimgrp[area]
        htheta[area] = str_group["ave_envelopes"]["high_theta"][:]#.squeeze()
        ltheta[area] = str_group["ave_envelopes"]["low_theta"][:]#.squeeze()
    

# %%
spkcnts = session.presentationwise_spike_counts(
    bin_edges=bin_edges,
    stimulus_presentation_ids=g.index,
    unit_ids=vis_units.index
)

# %%
### Remove units that essential don't fire for an entire stimulus presentation epoch
#low_act_unit_mask = np.any(spkcnts.mean(axis=1)/win_s<0.1,axis=0)
#spkcnts = spkcnts[:,:,~low_act_unit_mask]
# %%
# Reshape arrays to concatenate stimulus presentations

spkcnts = spkcnts.stack(stacked_axis=(spkcnts.dims[0],spkcnts.dims[1])).transpose("stacked_axis", spkcnts.dims[2])
speed = speed.reshape(-1)
for key, pwr in htheta.items():
    htheta[key] = pwr.reshape(-1)
for key, pwr in ltheta.items():
    ltheta[key] = pwr.reshape(-1)

t = np.arange(speed.shape[0])*win_s


# %%
mean_rates = spkcnts.mean(axis=0)/win_s
spkcnts = spkcnts[:,mean_rates<5]
# %%
zscore = spkcnts - spkcnts.mean(axis=0)
zscore /= zscore.std(axis=0)
# %%
from sklearn.decomposition import PCA
pca = PCA(n_components=1)
pca.fit(zscore.values)
weights = pca.components_.squeeze()
sorted_unitids = np.argsort(weights)

# %%
# Compute running scores and compare across sorted units based on PCA. If low PCA weight units have higher running score than high PCA weight units, flip order 
is_run = speed >= 0.5
fr_running = spkcnts[is_run,:].mean(axis=0)
fr_stat = spkcnts[~is_run,:].mean(axis=0)

running_score = (fr_running - fr_stat) / (fr_running + fr_stat)

PCAminus = running_score[sorted_unitids[:len(sorted_unitids)//3]]
PCAnull = running_score[sorted_unitids[len(sorted_unitids)//3:-len(sorted_unitids)//3]]
PCAplus = running_score[sorted_unitids[-len(sorted_unitids)//3:]]

# If PCAminus running score is higher that PCAplus, flip the sorted_unitids array and swap arrays
if PCAminus.mean() > PCAplus.mean():
    sorted_unitids = np.flip(sorted_unitids)
    PCAminus,PCAplus = PCAplus,PCAminus

# %%
single_box_width = 0.5
plt.violinplot(dataset=[PCAminus,PCAnull,PCAplus],positions=[0,1,2],widths=single_box_width,showmeans=True,showextrema=False)
plt.xticks([0,1,2],labels=['PCA-','PCA0','PCA+'])

PCAdata = [PCAminus,PCAnull,PCAplus]


ax = plt.gca()
for stateidx in range(len(PCAdata)):
    jitter_noise = np.random.normal(0, single_box_width / 15, PCAdata[stateidx].shape[0])
    jitter_noise = np.clip(jitter_noise,-single_box_width/10,single_box_width/10)
    x_jitter = jitter_noise

    ax.scatter(x_jitter + stateidx, PCAdata[stateidx],
               alpha=0.6, s=2, zorder=3, color='C00')

ax.spines[['right', 'top']].set_visible(False)
ax.set_ylabel('Running score')

# %%
from scipy.ndimage import gaussian_filter1d
fig, axes = plt.subplots(4,1,height_ratios=[0.1,0.1,0.1,0.7],sharex=True)

tstart = 0
tend = 200#np.inf

tmask = (t>=tstart)*(t< tend)

filter_data = True
sigma_smooth = 2

ax = axes[0]
if filter_data:
    pltdata = gaussian_filter1d(speed,sigma=sigma_smooth)
else:
    pltdata = speed
ax.plot(t[tmask],pltdata[tmask],lw=0.25)
ax.spines[['right', 'top', 'bottom']].set_visible(False)
ax.tick_params(bottom=False, labelbottom=False)


ax = axes[1]
for key,pwr in htheta.items():
    if filter_data:
        pltdata_htheta = gaussian_filter1d(pwr,sigma=sigma_smooth)
    else:
        pltdata_htheta = pwr
    ax.plot(t[tmask],pltdata_htheta[tmask],lw=0.25,color='k')
#ax.plot(t[tmask],pltdata_ltheta[tmask],lw=0.25,color=[0.3,0.3,0.3])
ax.spines[['right', 'top', 'bottom']].set_visible(False)
ax.tick_params(bottom=False, labelbottom=False)

ax = axes[2]
low_weight_unit_mask = np.zeros(len(sorted_unitids),dtype=np.bool_)
low_weight_unit_mask[:len(sorted_unitids) // 10] = True
ave_activity = zscore.values[:,sorted_unitids[low_weight_unit_mask]].mean(axis=1)*win_s

if filter_data:
    pltdata = gaussian_filter1d(ave_activity,sigma=sigma_smooth)
else:
    pltdata = ave_activity
ax.plot(t[tmask],pltdata[tmask],lw=0.25)
ax.spines[['right', 'top', 'bottom']].set_visible(False)
ax.tick_params(bottom=False, labelbottom=False)

ax = axes[3]

y = np.flip(np.arange(len(spkcnts.unit_id.values)))
x = t[tmask]
X,Y = np.meshgrid(x,y)
ax.pcolormesh(X,Y,zscore.values[np.ix_(tmask,sorted_unitids)].T,cmap='gray_r',vmin=0,vmax=3)
ax.spines[['right', 'top']].set_visible(False)
ax.set_xlabel('Time (s)')


# %%
win_s = 0.001
bin_edges = np.arange(dur//win_s + 1)*win_s
spkcnts = session.presentationwise_spike_counts(
    bin_edges=bin_edges,
    stimulus_presentation_ids=g.index,
    unit_ids=visp_units.index
)

spkts = session.presentationwise_spike_times(
    stimulus_presentation_ids=g.index,
    unit_ids=visp_units.index
)
# %%
org_unit_ids = spkcnts.unit_id.values
spkcnts = spkcnts.stack(stacked_axis=(spkcnts.dims[0],spkcnts.dims[1])).transpose("stacked_axis", spkcnts.dims[2])

mean_rates = spkcnts.mean(axis=0)/win_s
spkcnts = spkcnts[:,mean_rates<5]

# %%
spkts = spkts[np.isin(spkts.unit_id, org_unit_ids[mean_rates<5])]
# %%
filtered_unit_ids = org_unit_ids[mean_rates<5]
# %%
pop_rate_hz = spkcnts.mean(axis=1) / win_s

# %%
t = bin_edges[:-1]

tstart = 5.9
tend = 6.1
tmask = (t>=tstart)*(t< tend)

fig, axes = plt.subplots(2,1,height_ratios=[0.1,0.9],sharex=True)

ax = axes[0]
ax.plot(t[tmask],gaussian_filter1d(pop_rate_hz[tmask],sigma=10),lw=0.25)

ax = axes[1]
sorter = np.argsort(filtered_unit_ids)
indices = sorter[np.searchsorted(filtered_unit_ids, spkts.unit_id.values, sorter=sorter)]


x = spkts.time_since_stimulus_presentation_onset.values
spkmask = (x>=tstart)*(x< tend)
y = indices
ax.plot(x[spkmask],y[spkmask],'.',ms=1)


ax.spines[['right', 'top']].set_visible(False)
ax.set_xlabel('Time (s)')
# %%
from scipy.signal import butter, sosfiltfilt, hilbert
sos = butter(10, (2,8), btype="bandpass", fs=1/win_s, output="sos", analog=False)
x_band = sosfiltfilt(sos, pop_rate_hz)
pop_rate_env = np.abs(hilbert(x_band))
# %%
ax = plt.gca()
ax.plot(t[tmask],gaussian_filter1d(pop_rate_hz[tmask],sigma=10),lw=0.25)
ax.plot(t[tmask],gaussian_filter1d(pop_rate_hz[tmask],sigma=50),lw=0.25)
ax.plot(t[tmask],x_band[tmask],lw=0.25)

ax.plot(t[tmask],pop_rate_env[tmask],lw=0.25)
# %%
plt.hist(pop_rate_env,bins='auto')
# %%
from scipy.signal import welch
nper = int(2. * 1/win_s)
f, p = welch(gaussian_filter1d(pop_rate_hz[tmask],sigma=10), fs=1/win_s, nperseg=nper)  
# %%
in_band = (f >= 2) & (f <= 8)
broad = (f >= 1) & (f <= 100)
abs_p = np.trapz(p[in_band], f[in_band], axis=0)
rel_p = abs_p / np.trapz(p[broad], f[broad], axis=0)
# %%
abs_p
# %%
from scipy import signal
def compute_psd(mysignal,fs):
    
    f, t, Sx = np.abs(np.array(signal.stft(mysignal, fs, nperseg=500),dtype=object))#2048), 

    return f, t, Sx
# %%
f, t_psd, Sx = compute_psd(gaussian_filter1d(pop_rate_hz,sigma=10),1/win_s)
# %%
in_band = (f >= 2) & (f <= 8)
abs_p = np.trapz(Sx[in_band], f[in_band], axis=0)
# %%

tstart = 23
tend = 24.5
tmask = (t>=tstart)*(t< tend)
tmask_psd = (t_psd>=tstart)*(t_psd<= tend)

ax = plt.gca()
ax.plot(t[tmask],gaussian_filter1d(pop_rate_hz,sigma=10)[tmask],lw=0.25)
ax.plot(t_psd[tmask_psd],abs_p[tmask_psd])
# %%
plt.hist(abs_p,bins='auto')

# %%
tstart = 5.5
tend = 7
tmask_psd = (t_psd>=tstart)*(t_psd<= tend)
tmask = (t>=tstart)*(t< tend)

ax = plt.gca()
ax.plot(t[tmask],gaussian_filter1d(pop_rate_hz,sigma=10)[tmask],lw=0.25)
ax.plot(t_psd[tmask_psd],abs_p[tmask_psd])
# %%
