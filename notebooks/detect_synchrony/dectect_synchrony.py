# %%
from os import sync
from allen_ephys.session_data import Session_data
from allen_ephys.session_utils import *
from allen_ephys.lfp_utils import *
from allen_ephys.signal_processing_utils import *
from allen_ephys.nsi import *
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import copy
import pickle
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
# %%
class Plot_utils:
    def __init__(self):
        pass

    def sort_units_by_episode_phase_lock(self,data,tstart,tstop):
        tmask = (data.time_bins[:-1]>=tstart)*(data.time_bins[:-1]<= tstop)
        twopi_phase = data.oscillation_metadata["phase"] % (2*np.pi)
        twopi_phase = twopi_phase[tmask]

        ppcs = -np.inf*np.ones(len(data.raster))
        ppcs_weights = np.ones(len(data.raster))
        for i,spkts in enumerate(data.raster):
            spkts_aligned_to_episode = spkts[(spkts>=tstart)*(spkts<tstop)] - tstart
            if len(spkts_aligned_to_episode)>2:
                spike_idx = np.floor(spkts_aligned_to_episode * fs).astype(int)
                u = twopi_phase[spike_idx]

                ppc = np.abs([np.cos(spike_phase) for spike_phase in u]).mean()
                ppcs[i] = ppc
                ppcs_weights[i] = len(spike_idx)

        sorted_raster = [data.raster[i] for i in np.argsort(ppcs)]

        return sorted_raster,ppcs

    def plot_episode(self,data,episode,true_episode=True):

        tstart = episode["start"]
        tstop = episode["end"]

        if true_episode:
            plt_tstart = tstart-0.5
            plt_tend = tstop+0.5
        else:
            plt_tstart = tstart
            plt_tend = tstop     
        
        #sorted_raster,_ = self.sort_units_by_episode_phase_lock(data,tstart,tstop)
        sorted_raster = data.raster
        fig, axes = plt.subplots(5,1,height_ratios=[0.1,0.1,0.1,0.1,0.6],sharex=True)

        ax = axes[0]
        tmask = (data.r_mid>=plt_tstart)*(data.r_mid< plt_tend)
        ax.plot(data.r_mid[tmask],data.r_vel[tmask],lw=1)
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylabel('Speed')
        ax.set_ylim([1.2*np.min(data.r_vel[tmask]),1.2*np.max(data.r_vel[tmask])])

        tmask = (data.time_bins[:-1]>=plt_tstart)*(data.time_bins[1:]<= plt_tend)
        ax = axes[1]
        ax.plot(data.time_bins[:-1][tmask],data.poprate[tmask],lw=1)
        ax.set_ylabel('Pop.\nrate')
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylim([0,1.2*np.max(data.poprate[tmask])])

        ax = axes[2]
        #twopi_phase = data.oscillation_metadata["phase"] % (2*np.pi)
        #ax.plot(data.time_bins[:-1][tmask],twopi_phase[tmask],lw=1)
        ax.set_ylabel('Phase')
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_yticks([0,2*np.pi],labels=[0,r'$2\pi$'])

        ax = axes[3]
        tmask = (data.lfp.time>=plt_tstart)*(data.lfp.time<= plt_tend)
        ax.plot(data.lfp.time[tmask],data.delta_pLFP[tmask],lw=1)
        ax.set_ylabel('Pwr\nenv')
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylim([0,np.maximum(1.2*np.max(data.delta_pLFP[tmask]), data.oscillation_metadata["thr"])])
        ax.hlines(data.oscillation_metadata["thr"],xmin=plt_tstart,xmax=plt_tend,color="grey",linestyle="--",label="Osc. thr.")

        ax = axes[4]

        for i, spkts in enumerate(sorted_raster):
            cond = (spkts>plt_tstart) & (spkts<plt_tend)
            ax.plot(spkts[cond], i+0*spkts[cond], '.', ms=1, color='k')

        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Unit id')
        if true_episode:
            ax.axvspan(tstart, tstop, color="orange", alpha=0.3, label="Target Period")


class Detect_Synchrony(Session_data):

    def compute_population_rates(self,fs=100,sigma=None):
        self.fs = fs
        self.sigma_smooth = sigma
        self._get_bins(fs)

        self.poprates = []
        for time_bins, raster in zip(self.time_bins,self.rasters):
            self.poprates.append(self._get_population_rate(time_bins,raster,sigma=self.sigma_smooth))

    
    def _get_bins(self,fs=100):
        
        self.time_bins = []
        for row in self.stim_presentations.itertuples():
            T = row.stop_time - row.start_time
            self.time_bins.append(np.arange(np.ceil(T*fs).astype(int) + 1)/fs)

    
    def _get_population_rate(self, time_bins, raster, sigma=None):
        nunits = len(raster)
        spike_times = np.concatenate(raster)
        r, _ = np.histogram(spike_times, time_bins)
        r = r * self.fs # multiply by sampling frequency (same as divide by dt) to get rate per bin
        r = r / nunits
        if sigma is None:
            return r
        return gaussian_filter1d(r, sigma * self.fs)

    
    def compute_pLFP(self,pLFP_params):

        self.pLFPs = []
        for LFPslc in self.LFPslcs:
            pLFP_freqs, pLFP,_,_ = compute_wavelet_transform(LFPslc.values*1e6, self.fs_LFP, pLFP_params['pLFP_band'], n_freqs=pLFP_params['pLFP_nfreqs'], zscore_signal=True,select_max_freq=True,amplitude_normalization=True)

            self.pLFPs.append(pLFP)
            self.pLFP_freqs = pLFP_freqs

        self.delta_pLFPs = []
        for pLFP in self.pLFPs:
            self.delta_pLFP_freqs, delta_pLFP,_,_ = compute_wavelet_transform(pLFP, self.fs_LFP, pLFP_params['delta_band'], n_freqs=pLFP_params['delta_pLFP_nfreqs'], zscore_signal=True,select_max_freq=True,amplitude_normalization=True)
            self.delta_pLFPs.append(delta_pLFP)

        self.delta_poprates = []
        for poprate in self.poprates:
            delta_poprate = compute_wavelet_transform(poprate, self.fs, pLFP_params['delta_band'], n_freqs=pLFP_params['delta_pLFP_nfreqs'],select_max_freq=True, zscore_signal=True,amplitude_normalization=True)[1]
            self.delta_poprates.append(delta_poprate)


    def _wavelet_oscillations(self,signal,fs,thr=100,band=(2,8),n_freqs=5,min_cycles=3,zscore_signal=True):
        episodes, wavelet_data = detect_oscillation_episodes_wavelet(signal, fs, thr, band=band, min_cycles=min_cycles,
                                    n_freqs=n_freqs, bandwidth=1.5, center=1.0,zscore_signal=zscore_signal)

        return episodes, wavelet_data


    def detect_synchrony(self,stimwise_signal,fs,threshold,pLFP_params):
        self.stimwise_episodes = []
        self.stimwise_oscillation_metadata = []
        for signal in stimwise_signal:
            
            episodes, oscillation_metadata = self._wavelet_oscillations(signal, fs, thr=threshold, band=pLFP_params['delta_band'], n_freqs=pLFP_params['delta_pLFP_nfreqs'], min_cycles=3)

            self.stimwise_episodes.append(episodes)
            self.stimwise_oscillation_metadata.append(oscillation_metadata)

    def compute_episode_statistics(self):

        self.SI = self.synchrony_index_all_episodes()
        self.episode_durations = []
        self.episode_intervals = []
        self.episode_delta_poprates = []
        for episodes, delta_poprate, time_bins in zip(self.stimwise_episodes,self.delta_poprates,self.time_bins):
            for episode in episodes:
                self.episode_durations.append(episode["end"] - episode["start"])
                
                mask = (time_bins[:-1] >= episode["start"]) * (time_bins[1:] < episode["end"])
                self.episode_delta_poprates.append(delta_poprate[mask])

            for episode_1, episode_2 in zip(episodes[:-1], episodes[1:]):
                self.episode_intervals.append(episode_2["start"] - episode_1["end"])

        self.episode_durations = np.asarray(self.episode_durations) 

        self.episode_delta_poprates = [arr for arr in self.episode_delta_poprates if arr.size > 0]
        self.episode_delta_poprates = np.concatenate(self.episode_delta_poprates) if self.episode_delta_poprates else np.array([])

        self.episode_intervals = np.asarray(self.episode_intervals) 

    def synchrony_index_all_episodes(self):
        Vs = []
        Vs_ind = [[] for _ in range(len(self.rasters[0]))]
        nunits = len(self.rasters[0])
        for time_bins, raster, poprate, episodes in zip(self.time_bins,self.rasters,self.poprates,self.stimwise_episodes):
            tmask = np.zeros(len(time_bins)-1,dtype=bool)
            for episode in episodes:
                tstart = episode["start"]
                tstop = episode["end"]
                tmask += (time_bins[:-1]>=tstart)*(time_bins[1:]<= tstop)

            V = poprate[tmask]
            Vs.append(V)

            ind_rates = [self._get_population_rate(time_bins, [spkts], sigma=self.sigma_smooth) for spkts in raster]

            for unitidx, rate in enumerate(ind_rates):
                Vs_ind[unitidx].append(rate[tmask])

        Vs = np.concatenate(Vs)
        sigma_V = Vs.var()

        sigma_Vi = 0
        for Vind in Vs_ind:
            Vind = np.concatenate(Vind)
        
            sigma_Vi += Vind.var()
        sigma_Vi /= nunits

        SI = sigma_V/sigma_Vi
        return SI

# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_available_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

sessions = sessions[sessions.index.isin(session_ids)] # Keep only rows corresponding to downloaded data
# Exclude any downloaded wild type data
sessions = sessions[~(sessions.genotype.values == 'wt/wt')]
session_ids = session_ids[np.isin(session_ids,sessions.index.values)]

pLFP_params = {'pLFP_band':[30,140], # Hz 
                   'pLFP_nfreqs':10,
                   'delta_band':[1,8], # Hz
                   'delta_pLFP_nfreqs':5
                }

with open("../processed_data/synchrony_detection/selected_channels.pkl", "rb") as file:
    selected_channels = pickle.load(file)
# %%
DATA = [Detect_Synchrony(session_id,selected_channels,data_path) for session_id in session_ids]
pltutil = Plot_utils()

# %%
fs = 100 # Should be in a parameter dict
sigma_smooth = 1/fs # 10 ms

area = "VISp"
stimname = "all"
DATA_AREA = [data for data in DATA if area in data.available_areas]

[data.load_stimulus_presentation_data(area,stimname) for data in DATA_AREA]
[data.compute_population_rates(fs,sigma_smooth) for data in DATA_AREA]
[data.compute_pLFP(pLFP_params) for data in DATA_AREA]

# %%
# Weight each session equally, take mean over means
thresholds = np.linspace(1,9,9)

episode_delta_poprate = []
episode_intervals = []
SIs = []
for threshold in thresholds:


    [data.detect_synchrony(data.pLFPs,data.fs_LFP,threshold,pLFP_params) for data in DATA_AREA]
    [data.compute_episode_statistics() for data in DATA_AREA]

    episode_delta_poprate.append(np.vstack([data.episode_delta_poprates.mean() for data in DATA_AREA]))
    episode_intervals.append(np.vstack([data.episode_intervals.mean() for data in DATA_AREA]))
    SIs.append(np.vstack([data.SI for data in DATA_AREA]))

episode_delta_poprate = np.column_stack(episode_delta_poprate)
episode_intervals = np.column_stack(episode_intervals)
SIs = np.column_stack(SIs)

# %%

xdata = 1/np.asarray(thresholds)
# fitting an exponential
from scipy.optimize import curve_fit
def exp(t, alpha,c,a,t0):
    return c+a*np.exp(-alpha*(t-t0))
fit = curve_fit(exp, xdata, episode_delta_poprate, p0=[1,np.min(episode_delta_poprate),np.max(episode_delta_poprate),0])
# %%

fig, axes = plt.subplots(3,1,figsize=(3,3*3),sharex=False,layout="constrained")
#[axes[0].plot(thresholds, ydata, label="Mean delta population rate") for ydata in episode_delta_poprate]
axes[0].plot(thresholds, np.nanmean(episode_delta_poprate,axis=0), label="Mean delta population rate")
#axes[0].plot(xdata, exp(xdata, *fit[0]), 'r:')
axes[0].set_ylabel('Mean delta pop. rate (Hz)')
axes[1].plot(thresholds, np.nanmean(SIs,axis=0), label="Mean synchrony")
axes[1].set_ylabel('Rel. synchrony index (normalized)')
axes[2].plot(thresholds, np.nanmean(episode_intervals,axis=0), label="Mean interval between episodes")
axes[2].set_ylabel('Mean interval between episodes (s)')
axes[2].set_xlabel('Oscillation threshold (1/uV)')
# %%

threshold = 210#thresholds[0]#thresholds[np.argmax(mean_delta_pLFP_at_threshold[~np.isnan(mean_delta_pLFP_at_threshold)])]
data.episodes, data.oscillation_metadata = wavelet_oscillations(data.poprate, data.fs, thr=threshold, band=pLFP_params['delta_band'], n_freqs=pLFP_params['delta_pLFP_nfreqs'], min_cycles=3)
synchrony_indices = synchrony_index(data,sigma_smooth)
data.sorted_episodes = [data.episodes[i] for i in np.flip(np.argsort(synchrony_indices))]
# %%
pltutil.plot_episode(data,data.sorted_episodes[-1],true_episode=True)

# %%


# %%
thresholds = np.linspace(20,80,21)
