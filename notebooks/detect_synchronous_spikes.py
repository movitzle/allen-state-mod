# %%
import numpy as np
import pandas as pd
from allen_ephys.session_utils import get_session_ids, import_session, get_available_areas, get_available_sessions
from allen_ephys.lfp_utils import get_lfp, get_lfp_envelopes
from allen_ephys.signal_processing_utils import detect_oscillation_episodes_hilbert, detect_oscillation_episodes_wavelet
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import pywt
# %%

data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_available_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

# %%
session_id = session_ids[1]#774875821
session = import_session(session_id,data_root=data_path,include_lfp=True)
area_acronyms = get_available_areas(session,data_path)
#stim = session.stimulus_presentations
stim_epochs = session.get_stimulus_epochs()


# %%
DISCARD_HIGH_FIRING_NEURONS = False
FIRING_THRESHOLD = 5
# %%

# NEEDS IMPROVEMENT, ONLY SELECTS FIRST EPOCH

stimname = 'spontaneous'
### Get stimulus presentation information
if stimname == 'gratings':
    g = stim_epochs[stim_epochs.stimulus_name == "drifting_gratings_75_repeats"].iloc[0]
    dur = (g.stop_time - g.start_time)
elif stimname == 'spontaneous':
    g = stim_epochs[stim_epochs.stimulus_name == "spontaneous"]
    g = g[g.duration == np.max(g.duration.values)]
    g = g.iloc[0]
    dur = (g.stop_time - g.start_time)
elif stimname == 'natural':
    g = stim_epochs[stim_epochs.stimulus_name == "natural_movie_one_more_repeats"].iloc[0]
    dur = (g.stop_time - g.start_time)
elif stimname == 'all':
    start_time = stim_epochs.start_time[0]
    stop_time = stim_epochs.stop_time.values[-1]
    g = pd.DataFrame([[start_time,stop_time]],columns=["start_time","stop_time"]).iloc[0]
    dur = (g.stop_time - g.start_time)
# %%
r_mid = session.running_speed["start_time"] + \
    (session.running_speed["end_time"] - session.running_speed["start_time"]) / 2 - g.start_time # align to stimulus epoch
r_vel = session.running_speed.velocity.values

# %%

import numpy as np
from scipy.signal import welch, find_peaks
from scipy.ndimage import gaussian_filter1d

def isi_shuffle(spikes, rng):
    out = []
    for s in spikes:
        if len(s) < 3:
            out.append(s); continue
        isi = np.diff(s)
        out.append(s[0] + np.concatenate(([0.0], np.cumsum(rng.permutation(isi)))))
    return out
def get_bins(T,fs=100):
    bins = np.arange(np.ceil(T*fs).astype(int) + 1)/fs
    return bins

def pop_rate(spike_times, bins, fs, sigma=None):
    spike_times = np.concatenate(spike_times)
    r, _ = np.histogram(spike_times, bins)
    r = r * fs # multiply by sampling frequency (same as divide by dt) to get rate per bin
    if sigma is None:
        return r
    return gaussian_filter1d(r, sigma * fs)

def band_peak(rate, fs, band=(2, 8)):
    # window long enough for ~0.5 Hz resolution

    if len(rate)> 2*int(4*fs):
        f, P = welch(rate - rate.mean(), fs, nperseg=int(4 * fs), noverlap=int(2 * fs))
    else:
        nperseg = int(len(rate) / 2)
        noverlap = int(nperseg / 2)
        f, P = welch(rate - rate.mean(), fs, nperseg=nperseg, noverlap=noverlap)


    m = (f >= band[0]) & (f <= band[1])
    return f, P, f[m][np.argmax(P[m])], P[m].max()

def autocorr(x, fs, maxlag_s=2):
    x = x - x.mean()
    ac = np.correlate(x, x, 'full')[len(x)-1:]
    ac /= ac[0]
    return np.arange(len(ac))/fs, ac


# %%
units = session.units
visp_units = units[units["structure_acronym"] == "VISp"]
visp_unit_ids = np.unique(visp_units.index.values)

spikes = []
for i in visp_unit_ids:
    cond = (session.spike_times[i]>=g.start_time) & (session.spike_times[i]<g.stop_time)
    spkts = session.spike_times[i][cond] - g.start_time

    if not DISCARD_HIGH_FIRING_NEURONS:
        spikes.append(spkts)
    elif len(spkts)/(g.stop_time - g.start_time) < FIRING_THRESHOLD: # compute mean firing rate, keep if below threshold
        spikes.append(spkts)

# %%

fs = 100 # dt = 1/fs
dt = 1/fs
rng = np.random.default_rng(0)

bin_edges = get_bins(dur,fs)
poprate = pop_rate(spikes, bin_edges, fs, sigma=dt)
f, P, peak_obs, mean_obs = band_peak(poprate, fs)
# %%
lfp,fs_lfp,probe_id = get_lfp(session,"VISp",select_channel="max",test_band=(2,8),return_with_probe_id=True)
lfp = lfp.assign_coords(time=lfp.time - g.start_time) # align lfp time stamps to the stimulus epoch
pwr_env = get_lfp_envelopes(lfp,fs_lfp, BANDS={'theta': (2,8)})
# %%
hilbert_oscillations = detect_oscillation_episodes_hilbert(poprate, fs, thr=100, band=(2, 8), min_cycles=3)


# %%
wavelet_oscillations = detect_oscillation_episodes_wavelet(poprate, fs, thr=100, band=(2, 8), min_cycles=3,
                                 n_freqs=13, bandwidth=1.5, center=1.0)


# %% 

def synchrony_index(episodes):
    SIs = []
    ind_rates = [pop_rate([spkts], bin_edges,fs, sigma=dt) for spkts in spikes]
    for episode in episodes:
        try:
            tstart = episode[0]
            tstop = episode[1]
        except:
            tstart = episode["start"]
            tstop = episode["end"]
        tmask = (bin_edges[:-1]>=tstart)*(bin_edges[1:]<= tstop)
        V = poprate[tmask] / len(spikes)
        sigma_V = V.var()

        sigma_Vi = 0
        for rate in ind_rates:
            sigma_Vi += rate[tmask].var()
        sigma_Vi /= len(spikes)

        SI = sigma_V/sigma_Vi
        SIs.append(SI)

    return np.asarray(SIs)

def sort_by_phase_lock(twopi_phase,tmask,tstart,tstop):

    ppcs = -np.inf*np.ones(len(spikes))
    ppcs_weights = np.ones(len(spikes))
    for i,spkts in enumerate(spikes):
        spkts_aligned_to_episode = spkts[(spkts>=tstart)*(spkts<tstop)] - tstart
        if len(spkts_aligned_to_episode)>2:
            spike_idx = np.floor(spkts_aligned_to_episode * fs).astype(int)
            u = twopi_phase[tmask][spike_idx]

            ppc = np.abs([np.cos(spike_phase) for spike_phase in u]).mean()
            ppcs[i] = ppc
            ppcs_weights[i] = len(spike_idx)

    sorted_spikes = [spikes[i] for i in np.argsort(ppcs)]

    return sorted_spikes,ppcs

def plot_episode(env,twopi_phase,tstart,tstop,true_episode=True):

    episode_dur = tstop - tstart
    if true_episode:
        plt_tstart = tstart-0.5
        plt_tend = tstop+0.5
    else:
        plt_tstart = tstart
        plt_tend = tstop     

    tmask = (bin_edges[:-1]>=tstart)*(bin_edges[:-1]<= tstop)
    
    sorted_spikes,_ = sort_by_phase_lock(twopi_phase,tmask,tstart,tstop)

    fig, axes = plt.subplots(5,1,height_ratios=[0.1,0.1,0.1,0.1,0.6],sharex=True)

    ax = axes[0]
    tmask = (r_mid>=plt_tstart)*(r_mid< plt_tend)
    ax.plot(r_mid[tmask],r_vel[tmask],lw=1)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylabel('Speed')
    ax.set_ylim([1.2*np.min(r_vel[tmask]),1.2*np.max(r_vel[tmask])])

    tmask = (bin_edges[:-1]>=plt_tstart)*(bin_edges[1:]<= plt_tend)
    ax = axes[1]
    ax.plot(bin_edges[:-1][tmask],poprate[tmask],lw=1)
    ax.set_ylabel('Pop.\nrate')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim([0,1.2*np.max(poprate[tmask])])

    ax = axes[2]
    ax.plot(bin_edges[:-1][tmask],twopi_phase[tmask],lw=1)
    ax.set_ylabel('Phase')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_yticks([0,2*np.pi],labels=[0,r'$2\pi$'])

    ax = axes[3]
    tmask = (lfp.time>=plt_tstart)*(lfp.time<= plt_tend)
    ax.plot(lfp.time[tmask],env[tmask],lw=1)
    ax.set_ylabel('Pwr\nenv')
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_ylim([0,1.2*np.max(env[tmask])])



    ax = axes[4]

    for i, spkts in enumerate(sorted_spikes):
        cond = (spkts>plt_tstart) & (spkts<plt_tend)
        ax.plot(spkts[cond], i+0*spkts[cond], '.', ms=1, color='k')

    ax.spines[['right', 'top']].set_visible(False)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Unit id')
    if true_episode:
        ax.axvspan(tstart, tstop, color="orange", alpha=0.3, label="Target Period")

# %%
tstart = 0
tend = dur

episodes = episodes_wavelet
env = pwr_env['theta']
twopi_phase = phase_wavelet% (2*np.pi)#hilbert % (2*np.pi)
plot_episode(env,twopi_phase,tstart,tend,true_episode=False)

SIs = synchrony_index(episodes)
argsorted_SI = np.argsort(SIs.flatten())
#shift = rng.integers(tmask.sum(), len(tmask)-tmask.sum())
#shifted = np.roll(tmask, shift)
#SIs_shifted.append(synchrony_index(shifted))

theta_pwr_episodes = []
for episode in episodes:
    try:
        tstart = episode["start"]
        tstop = episode["end"]
    except:
        tstart = episode[0]
        tstop = episode[1]

    tmask = (lfp.time>=tstart)*(lfp.time <= tstop)
    theta_pwr_episodes.append(np.nanmean(pwr_env["theta"][tmask]))

theta_pwr_episodes = np.asarray(theta_pwr_episodes)

plt.hist(SIs,bins='auto',alpha=0.7)
#plt.hist(SIs_shifted,bins='auto',alpha=0.7)
#np.mean(SIs),np.mean(SIs_shifted)
plt.figure()
plt.scatter(theta_pwr_episodes,SIs/np.max(SIs))
from sklearn.linear_model import LinearRegression
reg = LinearRegression().fit(theta_pwr_episodes.reshape((-1,1)),(SIs/np.max(SIs)).reshape((-1,1)))
plt.plot(theta_pwr_episodes, reg.coef_.flatten()*theta_pwr_episodes + reg.intercept_,color='k')
R2 = reg.score(theta_pwr_episodes.reshape((-1,1)),(SIs/np.max(SIs)).reshape((-1,1)))



tmask = (lfp.time>=g.start_time)*(lfp.time<= g.stop_time)
plt.vlines(np.median(pwr_env['theta'][tmask]),0,1,colors='k',linestyles='dashed')
print(f"R2-score: {R2}")
plt.ylabel("Norm. synchrony Index (SI)")
plt.xlabel("Ave. theta-band power")

# %%
plt.hist(pwr_env['theta'],bins='auto',density=True,label='Stim. epoch')
theta_pwr_episodes = []
for episode in episodes:
    try:
        tstart = episode["start"]
        tstop = episode["end"]
    except:
        tstart = episode[0]
        tstop = episode[1]

    tmask = (lfp.time>=tstart)*(lfp.time <= tstop)
    theta_pwr_episodes.append(pwr_env["theta"][tmask])
theta_pwr_episodes = np.concatenate(theta_pwr_episodes)
plt.hist(theta_pwr_episodes,bins='auto',density=True,alpha=0.7,label='Synch. episodes')
plt.xlabel('LFP Theta-band power')
plt.ylabel('Prob. density')
plt.legend()

plt.xlim([0,500])
# %%
for episodeidx in argsorted_SI:
    episode = episodes[episodeidx]
    try:
        tstart = episode["start"]
        tstop = episode["end"]
    except:
        tstart = episode[0]
        tstop = episode[1]

    env = pwr_env['theta']
    twopi_phase = phase_wavelet % (2*np.pi)

    plot_episode(env,twopi_phase,tstart,tstop)
# %%

tstart = 655
tstop = 660
episode_dur = tstop - tstart

env = env_hilbert
twopi_phase = phase_hilbert % (2*np.pi)


plot_episode(env,twopi_phase,tstart,tstop,true_episode=False)

tmask = (bin_edges[:-1]>=tstart)*(bin_edges[:-1]<= tstop)
_,ppcs = sort_by_phase_lock(twopi_phase,tmask,tstart,tstop)
synchrony_index(tmask)/np.max(SIs)


# %%
from scipy.signal import find_peaks
episode = episodes_hilbert[0]

tstart = episode[0]
tstop = episode[1]

episode_dur = tstop - tstart
plt_tstart = tstart-episode_dur/1.5
plt_tend = tstop+episode_dur/1.5

tmask = (bin_edges[:-1]>=tstart)*(bin_edges[:-1]<= tstop)

twopi_phase = phase_hilbert[tmask] % (2*np.pi)

ppcs = np.nan*np.zeros(len(spikes))
ppcs_weights = np.zeros(len(spikes))
for i,spkts in enumerate(spikes):
    aligned_spkts = spkts[(spkts>=tstart)*(spkts<tstop)] - tstart
    spike_idx = np.round(aligned_spkts * fs).astype(int)

    u = twopi_phase[spike_idx]
    if len(u)>=2:
        a, b = np.triu_indices(len(u), k=1)
        pairs = np.column_stack((u[a], u[b]))
        # pairwise phase consistency
        ppc = np.array([np.cos(pair[0] - pair[1]) for pair in pairs]).mean()
        ppcs[i] = ppc
        ppcs_weights[i] = len(spike_idx)
    else:
        ppcs[i] = -np.inf
ppcs_weights = ppcs_weights[~np.isin(ppcs,-np.inf)]
ppcs = ppcs[~np.isin(ppcs,-np.inf)]
phase_locked_sorted_ids = np.argsort(ppcs)

lags,ac = autocorr(poprate[tmask], 1/dt, maxlag_s=2)

peaks ,_= find_peaks(ac)
peaks = np.concatenate([[0],peaks])
plt.plot(lags,ac)
plt.plot(lags[peaks],ac[peaks],'x')

(1/np.diff(lags[peaks])).mean()

plt.figure()
plt.hist(ppcs[~np.isin(ppcs,-np.inf)],bins='auto')




plt.figure()
plt.plot(poprate[tmask]-poprate[tmask].mean())
peaks ,_= find_peaks(ac)
# %%
episode = episodes_wavelet[0]

tstart = episode["start"]
tend = episode["end"]

tmask = (bin_edges[:-1]>=tstart)*(bin_edges[:-1]<= tend)
lags,ac = autocorr(poprate[tmask], 1/dt, maxlag_s=2)

peaks ,_= find_peaks(ac,height=0,prominence=0.1)
peaks = np.concatenate([[0],peaks])
plt.plot(lags,ac)
plt.plot(lags[peaks],ac[peaks],'x')

(1/np.diff(lags[peaks])).mean()

# %%



























# %%



# %%

session_id = 774875821
session = import_session(session_id,data_root=data_path,include_lfp=True)


t0=115*60
duration=20*60

t0 = np.max([t0, session.running_speed.start_time.values[0]])
duration = np.min([duration, session.running_speed.end_time.values[-1]-t0])
stim_epochs = session.get_stimulus_epochs()
V1_units = session.units[session.units.structure_acronym == 'VISp'] # V1==VISp
V1_RASTER = []
for i in V1_units.index:
    cond = (session.spike_times[i]>=t0) & (session.spike_times[i]<(t0 + duration))
    V1_RASTER.append(session.spike_times[i][cond])
# %%
t0 = 7008.1
duration = 2
fig,ax = plt.subplots(1,1)
for i, spikes in enumerate(V1_RASTER):
    cond = (spikes>t0) & (spikes<(t0+duration))
    ax.plot(spikes[cond], i+0*spikes[cond], 'o', ms=0.4, color='darkblue')

# %%
t0=115*60
duration=20*60

aligned_V1_RASTER = [arr - t0 for arr in V1_RASTER]
rate, fs = pop_rate(aligned_V1_RASTER, duration, dt=0.01, sigma=0.01)
x, env, phase, episodes = oscillation_episodes(rate, fs, band=(2, 8), thr_sd=1.5, min_cycles=3)
# %%
for episode in episodes:
    t0 = episode[0]
    duration = episode[1] - episode[0]
    fig,ax = plt.subplots(1,1)
    for i, spikes in enumerate(aligned_V1_RASTER):
        cond = (spikes>t0) & (spikes<(t0+duration))
        ax.plot(spikes[cond], i+0*spikes[cond], 'o', ms=0.4, color='darkblue')
    