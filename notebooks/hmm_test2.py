# %%
import pandas as pd
import numpy as np
import os
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes
from allen_ephys.data_utils import get_spontaneous_time_stamps, get_running_speed, get_pupil_size, slice_and_scale_behavior, bin_behavior, bin_data, average_power
from hmmlearn import hmm
from scipy import signal
import matplotlib.pyplot as plt
# %%

log_data = False
sessions = get_sessions()
session_ids = get_session_ids()

sid = session_ids[7]
session = import_session(sid)

# %%
probe_lst = {probe_id : 
     list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
     for probe_id in get_available_probes(sid)}

probe_id = None
for key, values in probe_lst.items():
    if 'VISp' in values:
        probe_id = key

# %%
lfp = get_lfp(session,probe_id)

lfp_slice = slice_lfp_by_time(session,lfp)

lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)
# %%

lfp_visp = lfp_visp[:,::4]
lfp_visp.shape
# %%
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly

FS = 1250.0
BANDS = {"theta": (3, 8), "beta": (10, 30), "lgamma": (30, 50), "hgamma": (50, 80)}
SOS = {k: butter(11, v, btype="bandpass", fs=FS, output="sos",analog=False) for k, v in BANDS.items()}  # order 4: my choice

def band_envelopes(x, out_fs=100):
    """x: 1-D LFP for the whole recording. Returns (n_bands, n_time) at out_fs."""
    out = []
    for sos in SOS.values():
        env = np.abs(hilbert(sosfiltfilt(sos, x, axis=0)))        # filter the continuous trace first
        print(env.shape)
        out.append(resample_poly(env, int(out_fs), int(FS)))  # anti-aliased downsample (my choice)
    return np.stack(out)

# %%

FS_OUT = 100
feats = band_envelopes(lfp_visp,out_fs=FS_OUT)

# %%
tstart,tstop = get_spontaneous_time_stamps(session)

t_feats = lfp_visp.time.values[0] + np.arange(feats.shape[1])*(1/FS_OUT)

mask = (t_feats>=tstart) & (t_feats < tstop)
feats = feats[:,mask,:]

# %%
from einops import rearrange

feats_rearr = rearrange(feats, 'b t c -> t b c')

# %% Compute average power within 50 ms timebins
if log_data:
    clipped_feats_rearr = np.maximum(feats_rearr, 1e-3 * np.median(feats_rearr, axis=0, keepdims=True))
    X = np.log(clipped_feats_rearr)
else:
    X = feats_rearr
input_signals = (X - X.mean(axis=0,keepdims=True)) / X.std(axis=0,keepdims=True)


# %%

input_signals = rearrange(input_signals, 't b c -> t (b c)')


# %%
n_states = 3
hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=100)

hmm_model.fit(input_signals)

# %%
hmm_model.transmat_

# %%
hmm_model.startprob_

# %%

Z = hmm_model.predict(input_signals)

# %%
np.unique(Z,return_counts=True)


# %%
nch = lfp_visp.shape[1]

z_score_power = (feats_rearr - feats_rearr.mean(axis=0,keepdims=True)) / feats_rearr.std(axis=0,keepdims=True)

z_score_state_power_band = np.zeros((n_states,len(BANDS),nch))

for band in range(len(BANDS)):
    for state in range(n_states):
        state_power_band = z_score_power[Z == state,band,:]
        z_score_state_power_band[state,band,:] = state_power_band.mean(axis=0)


# %%
z_score_state_power_band.mean(axis=2)

# %%
hmm_model.score(input_signals) / (input_signals.shape[0]*input_signals.shape[1])

# %%

columns = ['stimulus_name', 'duration','level']

session.optogenetic_stimulation_epochs.drop_duplicates(columns).sort_values(by=columns).drop(columns=['start_time','stop_time'])

# %%
import xarray as xr

time_resolution = 0.0005 # 0.5 ms bins

bin_edges = np.arange(-0.01, 0.025, time_resolution)

def optotagging_spike_counts(bin_edges, trials, units):
    
    time_resolution = np.mean(np.diff(bin_edges))

    spike_matrix = np.zeros( (len(trials), len(bin_edges), len(units)) )

    for unit_idx, unit_id in enumerate(units.index.values):

        spike_times = session.spike_times[unit_id]

        for trial_idx, trial_start in enumerate(trials.start_time.values):

            in_range = (spike_times > (trial_start + bin_edges[0])) * \
                       (spike_times < (trial_start + bin_edges[-1]))

            binned_times = ((spike_times[in_range] - (trial_start + bin_edges[0])) / time_resolution).astype('int')
            spike_matrix[trial_idx, binned_times, unit_idx] = 1

    return xr.DataArray(
        name='spike_counts',
        data=spike_matrix,
        coords={
            'trial_id': trials.index.values,
            'time_relative_to_stimulus_onset': bin_edges,
            'unit_id': units.index.values
        },
        dims=['trial_id', 'time_relative_to_stimulus_onset', 'unit_id']
    )

# %%
trials = session.optogenetic_stimulation_epochs[(session.optogenetic_stimulation_epochs.duration > 0.009) & \
                                                (session.optogenetic_stimulation_epochs.duration < 0.02)]

units = session.units[session.units.structure_acronym.str.match('VIS')]

bin_edges = np.arange(-0.01, 0.025, 0.0005)

da = optotagging_spike_counts(bin_edges, trials, units)


baseline = da.sel(time_relative_to_stimulus_onset=slice(-0.01,-0.002))

baseline_rate = baseline.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008

evoked = da.sel(time_relative_to_stimulus_onset=slice(0.001,0.009))

evoked_rate = evoked.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008
# %%
cre_pos_units = da.unit_id[(evoked_rate / (baseline_rate + 1)) > 2].values
cre_pos_units

# %%
# get spike times from the first block of drifting gratings presentations 
drifting_gratings_presentation_ids = session.stimulus_presentations.loc[
    (session.stimulus_presentations['stimulus_name'] == 'spontaneous')
].index.values
drifting_gratings_presentation_ids

# %%
presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]


spk_times = session.presentationwise_spike_times(
    stimulus_presentation_ids=spontaneous_presentation_id.index.values,
    unit_ids=cre_pos_units
)
# %%
fr_rates = np.zeros((n_states,len(cre_pos_units)))

for unitidx, unit in enumerate(cre_pos_units):

    digitized = np.digitize(spk_times[spk_times.unit_id == unit].index.values, t_feats[mask]) - 1

    fr_rates[:,unitidx] = np.bincount(Z[digitized]) / (np.bincount(Z) / FS_OUT)


# %%

low_state = np.argmax(hmm_model.means_[:,:nch].mean(axis=1))
high_state = np.argmax(hmm_model.means_[:,2*nch:].mean(axis=1))
intermediate_state = np.setdiff1d(np.arange(3),np.asarray([low_state,high_state]))[0]
stateidx = np.asarray([low_state,intermediate_state,high_state])

# %%
((fr_rates[stateidx,:]-fr_rates[intermediate_state,:])/fr_rates[intermediate_state,:]).mean(axis=1) * 100
# %%
