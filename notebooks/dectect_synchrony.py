# %%
from allen_ephys.session_utils import *
from allen_ephys.lfp_utils import *
from allen_ephys.signal_processing_utils import *
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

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
        
        sorted_raster,_ = self.sort_units_by_episode_phase_lock(data,tstart,tstop)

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
        twopi_phase = data.oscillation_metadata["phase"] % (2*np.pi)
        ax.plot(data.time_bins[:-1][tmask],twopi_phase[tmask],lw=1)
        ax.set_ylabel('Phase')
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_yticks([0,2*np.pi],labels=[0,r'$2\pi$'])

        ax = axes[3]
        tmask = (data.lfp.time>=plt_tstart)*(data.lfp.time<= plt_tend)
        ax.plot(data.lfp.time[tmask],data.lfp_env[tmask],lw=1)
        ax.set_ylabel('Pwr\nenv')
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_ylim([0,1.2*np.max(data.lfp_env[tmask])])

        ax = axes[4]

        for i, spkts in enumerate(sorted_raster):
            cond = (spkts>plt_tstart) & (spkts<plt_tend)
            ax.plot(spkts[cond], i+0*spkts[cond], '.', ms=1, color='k')

        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Unit id')
        if true_episode:
            ax.axvspan(tstart, tstop, color="orange", alpha=0.3, label="Target Period")

class Session_data:

    def __init__(self,session_id,**session_params):

        self.session_params = session_params
        self.session = import_session(session_id,data_root=data_path,include_lfp=True)
        self.available_areas = get_available_areas(self.session,data_path)
        self.stim_epochs = self.session.get_stimulus_epochs()


    def get_stimulus_interval(self,stimname):
        ### Select time interval corresponding to the selected stimulus epoch
        if stimname == 'gratings':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "drifting_gratings_75_repeats"].iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'spontaneous':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            g = g[g.duration == np.max(g.duration.values)]
            g = g.iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'natural':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "natural_movie_one_more_repeats"].iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'all':
            start_time = self.stim_epochs.start_time[0]
            stop_time = self.stim_epochs.stop_time.values[-1]
            g = pd.DataFrame([[start_time,stop_time]],columns=["start_time","stop_time"]).iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)

        self.start_time = g.start_time
        self.end_time = g.stop_time


    def get_raster(self):
        units = self.session.units
        self.units = units[units["structure_acronym"] == self.area]
        self.unit_ids = np.unique(self.units.index.values)

        self.raster = []
        for i in self.unit_ids:
            cond = (self.session.spike_times[i]>=self.start_time) & (self.session.spike_times[i]<self.end_time)
            spkts = self.session.spike_times[i][cond]
            spkts -= self.start_time # align spike times to start of the stimulus epoch
            #if not self.session_params["DISCARD_HIGH_FIRING_NEURONS"]:
            #    self.raster.append(spkts)
            #elif len(spkts)/self.epoch_duration < self.session_params["FIRING_THRESHOLD"]: # compute mean firing rate, keep if below threshold
            self.raster.append(spkts)


    def load_activity_data(self,area,stimname):
        self.stimname = stimname
        self.area = area
    
        self.get_stimulus_interval(stimname)

        # Get spikes and load LFP
        self.get_raster()

        self.lfp,self.fs_lfp,self.probe_id = get_lfp(self.session,area,select_channel="max",test_band=(2,8),return_with_probe_id=True,timeinterval=(self.start_time,self.end_time))
        self.lfp = self.lfp.assign_coords(time=self.lfp.time - self.start_time) # align lfp time stamps to the stimulus epoch

        # Get running activity
        self.r_mid = self.session.running_speed["start_time"] + \
        (self.session.running_speed["end_time"] - self.session.running_speed["start_time"]) / 2 - self.start_time # align to stimulus epoch
        self.r_vel = self.session.running_speed.velocity.values


def get_bins(T,fs=100):
    #self.fs = fs
    time_bins = np.arange(np.ceil(T*fs).astype(int) + 1)/fs
    return time_bins

def get_population_rate(raster, time_bins, fs, sigma=None):
    spike_times = np.concatenate(raster)
    r, _ = np.histogram(spike_times, time_bins)
    r = r * fs # multiply by sampling frequency (same as divide by dt) to get rate per bin

    if sigma is None:
        return r
    return gaussian_filter1d(r, sigma * fs)

def wavelet_oscillations(signal,fs,thr=100,band=(2,8),n_freqs=5,min_cycles=3,zscore_signal=True):
    episodes, wavelet_data = detect_oscillation_episodes_wavelet(signal, fs, thr, band=band, min_cycles=min_cycles,
                                n_freqs=n_freqs, bandwidth=1.5, center=1.0,zscore_signal=zscore_signal)

    return episodes, wavelet_data

def synchrony_index(data,sigma_smooth):
    SIs = []
    ind_rates = [get_population_rate([spkts], data.time_bins, data.fs, sigma=sigma_smooth) for spkts in data.raster]
    for episode in data.episodes:
        try:
            tstart = episode[0]
            tstop = episode[1]
        except:
            tstart = episode["start"]
            tstop = episode["end"]
        tmask = (data.time_bins[:-1]>=tstart)*(data.time_bins[1:]<= tstop)

        V = data.poprate[tmask] / len(data.raster)
        sigma_V = V.var()

        sigma_Vi = 0
        for rate in ind_rates:
            sigma_Vi += rate[tmask].var()
        sigma_Vi /= len(data.rater)

        SI = sigma_V/sigma_Vi
        SIs.append(SI)

    return np.asarray(SIs)

# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_available_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)
# %%
session_id = session_ids[1]#774875821
data = Session_data(session_id,**{})
pltutil = Plot_utils()
data.available_areas

# %%
fs = 100 # Should be in a parameter dict
sigma_smooth = 1/fs

area = "VISp"
stimname = "spontaneous"
data.load_activity_data(area,stimname)

data.time_bins = get_bins(data.epoch_duration,fs)
data.poprate = get_population_rate(data.raster, data.time_bins, fs, sigma=sigma_smooth)
# %%
data.episodes, data.oscillation_metadata = wavelet_oscillations(data.poprate,fs,thr=150,band=(2,8),n_freqs=5,min_cycles=3)


# %%
# Compute envelope of LFP in the (2,8) Hz, report in units of micro Volt 
data.lfp_env = compute_wavelet_transform(data.lfp.values*1e6, data.fs_lfp, (2,8), n_freqs=5, bandwidth=1.5, center=1.0,zscore_signal=True)[1]

# %%
pltutil.plot_episode(data,data.episodes[0],true_episode=True)