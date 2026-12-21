# %%
from os import sync

from allen_ephys.session_utils import *
from allen_ephys.lfp_utils import *
from allen_ephys.signal_processing_utils import *
from allen_ephys.nsi import *
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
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

class Session_data:

    def __init__(self,session_id):
        self.session_id = session_id
        self.channel_inds = selected_channels["channels"][self.session_id]
        self.session = import_session(session_id,data_root=data_path,include_lfp=True)
        self.available_areas = get_available_areas(self.session,data_path)
        self.stim_epochs = self.session.get_stimulus_epochs()

        self.LFPs = {}
        self.fs_LFPs = {}
        for area in self.available_areas:
            channel_idx = self.channel_inds[area]["rel_channel_idx"]
            self.LFPs[area],self.fs_LFPs[area] = get_lfp(self.session,area,select_ch_idx=channel_idx)

    def load_stimulus_presentation_data(self,area,stimname):
        self.stimname = stimname
        self.stim_presentations = self.get_stimulus_presentations(stimname)
        self.LFPslcs, self.fs_LFP = self.load_activity_data(area,stimname)

    def get_stimulus_presentations(self,stimname):
        ### Select time interval corresponding to the selected stimulus epoch
        if stimname == 'drifting_gratings':
            stim_presentations = self.stim_epochs[self.stim_epochs.stimulus_name.str.contains("drifting_gratings")]
        elif stimname == 'spontaneous':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            stim_presentations = g[g.duration == np.max(g.duration.values)]
        elif stimname == 'natural_movie':
            stim_presentations = self.stim_epochs[self.stim_epochs.stimulus_name.str.contains("natural_movie")]
        elif stimname == 'all':
            start_time = self.stim_epochs[self.stim_epochs.stimulus_name == 'flashes'].stop_time.values[0]
            stop_time = self.stim_epochs[self.stim_epochs.stimulus_name == 'dot_motion'].start_time.values[0]
            stim_presentations = pd.DataFrame([[start_time,stop_time,stop_time-start_time,"all"]],columns=["start_time","stop_time","duration","all"])
        else:
            print("*** WARNING - STIMNAME NOT AVAILABLE - DEFAULTS TO 'SPONTANEOUS'")
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            stim_presentations = g[g.duration == np.max(g.duration.values)]
        return stim_presentations
    
    def load_activity_data(self,area,stimname):
        LFPslcs = []
        if area in self.available_areas:
            print(f"Loading data for {area} during {stimname} stimulus epoch")
            for row in self.stim_presentations.itertuples():
                self.stimname = stimname
                self.area = area

                LFPslc = self.LFPs[area].sel(time=slice(row.start_time,row.stop_time)).copy(deep=True)
                LFPslc = LFPslc.assign_coords(time=LFPslc.time - row.start_time) # align lfp time stamps to start of epoch
                LFPslcs.append(LFPslc)
            fs_LFP = self.fs_LFPs[area]

            return LFPslcs, fs_LFP
        else:
            print(f"Area {area} not available in this session. Available areas: {self.available_areas}")

def get_delta_oscillations(data,stimname,area):
    data.load_stimulus_presentation_data(area,stimname)

    delta_LFPs = []
    delta_pLFPs = []
    for lfp in data.LFPslcs:
        _, pLFP,_,_ = compute_wavelet_transform(lfp.values*1e6, data.fs_LFP, pLFP_params['pLFP_band'], n_freqs=pLFP_params['pLFP_nfreqs'], zscore_signal=True,select_max_freq=True,amplitude_normalization=True)
        
        # Characterizing the delta oscillation in V1 - NO PEAK FOUND IN pLFP!
        delta_freqs, delta_LFP = compute_wavelet_transform(lfp.values*1e6, data.fs_LFP, (1,10), n_freqs=40, bandwidth=1.5, center=1.0,zscore_signal=True,select_max_freq=False,amplitude_normalization=True)
        _, delta_pLFP = compute_wavelet_transform(pLFP, data.fs_LFP, (1,10), n_freqs=40, bandwidth=1.5, center=1.0,zscore_signal=True,select_max_freq=False,amplitude_normalization=True)

        delta_LFPs.append(delta_LFP)
        delta_pLFPs.append(delta_pLFP)

    return np.column_stack(delta_LFPs).mean(axis=1), np.column_stack(delta_pLFPs).mean(axis=1), delta_freqs

# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_available_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)
sessions = sessions[sessions.index.isin(session_ids)] # Keep only rows corresponding to downloaded data

# %%
# Exclude any downloaded wild type data
sessions = sessions[~(sessions.genotype.values == 'wt/wt')]
session_ids = session_ids[np.isin(session_ids,sessions.index.values)]


pLFP_params = {'pLFP_band':[30,140], # Hz 
                   'pLFP_nfreqs':10,
                   'delta_band':[1,8], # Hz
                   'delta_pLFP_nfreqs':5
                }

with open("./processed_data/synchrony_detection/selected_channels.pkl", "rb") as file:
    selected_channels = pickle.load(file)
# %%
stimnames = ["spontaneous","drifting_gratings","natural_movie","all"]

# %%

"""
deltaLFPs = {}
deltapLFPs = {}
for sidx,session_id in enumerate(session_ids):
    print(f"Session {sidx+1} of {len(session_ids)}")
    data = Session_data(session_id)

    for stimname in stimnames:
        if not stimname in list(deltaLFPs.keys()):
            deltaLFPs[stimname] = {}
            deltapLFPs[stimname] = {}

        for area in data.available_areas:
            if not area in list(deltaLFPs[stimname].keys()):
                deltaLFPs[stimname][area] = []
                deltapLFPs[stimname][area] = []
            delta_LFPs, delta_pLFPs, delta_freqs = get_delta_oscillations(data,stimname,area)

            deltaLFPs[stimname][area].append(delta_LFPs)
            deltapLFPs[stimname][area].append(delta_pLFPs)

# Stack all observation in rows
for stimname in deltaLFPs.keys():
    for area in deltaLFPs[stimname].keys():
        deltaLFPs[stimname][area] = np.vstack(deltaLFPs[stimname][area])
        deltapLFPs[stimname][area] = np.vstack(deltapLFPs[stimname][area])

delta_band_envelopes = {"delta_LFPs": deltaLFPs, "delta_pLFPs": deltapLFPs, "delta_freqs": delta_freqs}
with open("delta_band_envelopes.pkl", "wb") as f:
    pickle.dump(delta_band_envelopes, f, protocol=pickle.HIGHEST_PROTOCOL)
"""
# %%

with open("./processed_data/synchrony_detection/delta_band_envelopes.pkl", "rb") as file:
    delta_band_envelopes = pickle.load(file)

# %%
key = "delta_pLFPs"
ydata = delta_band_envelopes[key]
delta_freqs = delta_band_envelopes["delta_freqs"]
nstims = len(stimnames)
areas = list(ydata['spontaneous'].keys())
nareas = len(areas)

fig,axes = plt.subplots(nareas,nstims,figsize=(2*nstims,2*nareas),layout='constrained',sharex=True,sharey=True)

for stimidx, stimname in enumerate(stimnames):
    for areaidx,area in enumerate(areas):
        ax = axes[areaidx,stimidx]
        pltdata = np.mean(ydata[stimname][area],axis=0)
        pltdata_std = np.std(ydata[stimname][area],axis=0)
        ax.plot(delta_freqs,pltdata, label=fr'$\delta$ {key.split("_")[1]}')
        ax.fill_between(delta_freqs, pltdata - pltdata_std, pltdata + pltdata_std,alpha=0.5)


axes[0,0].legend()

for stimname, ax in zip(stimnames, axes[0,:]):
    ax.set_title(stimname)
for ax in axes[-1,:]:
    ax.set_xticks([0,2,4,6,8,10])
    ax.set_xlabel('Frequency (Hz)')
for area, ax in zip(areas, axes[:,0]):
    ax.set_ylabel(area + '\n Mean envelope ' + r'($\mu V$)')
    ax.text(1,13,f'n={ydata[stimnames[0]][area].shape[0]}')
