# %%
import pandas as pd
import numpy as np
import xarray as xr
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_running_speed, get_spontaneous_time_stamps
from hmmlearn import hmm
import matplotlib.pyplot as plt 
from einops import rearrange
import h5py
import os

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

def get_cre_positive_units(session):

    # threshold for optotagging: evoked / (baseline + 1) > threshold
    OPTO_THRES = 2
    columns = ['stimulus_name', 'duration','level']

    session.optogenetic_stimulation_epochs.drop_duplicates(columns).sort_values(by=columns).drop(columns=['start_time','stop_time'])

    time_resolution = 0.0005 # 0.5 ms bins

    bin_edges = np.arange(-0.01, 0.025, time_resolution)

    trials = session.optogenetic_stimulation_epochs[(session.optogenetic_stimulation_epochs.duration > 0.009) & \
                                                    (session.optogenetic_stimulation_epochs.duration < 0.02)]

    units = session.units[session.units.structure_acronym.str.match('VIS')]

    da = optotagging_spike_counts(bin_edges, trials, units)

    baseline = da.sel(time_relative_to_stimulus_onset=slice(-0.01,-0.002))

    baseline_rate = baseline.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008

    evoked = da.sel(time_relative_to_stimulus_onset=slice(0.001,0.009))

    evoked_rate = evoked.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008

    cre_pos_units = da.unit_id[(evoked_rate / (baseline_rate + 1)) > OPTO_THRES].values

    return cre_pos_units

def get_spontaneous_spiketimes(session,cre_pos_units):
    ### Get firing rates during spontaneous activity trials across inferred network states
    presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
    spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

    spk_times = session.presentationwise_spike_times(
        stimulus_presentation_ids=spontaneous_presentation_id.index.values,
        unit_ids=cre_pos_units
    )

    return spk_times
# %%

log_data = False
sessions = get_sessions()
session_ids = get_session_ids()

sid = session_ids[7]
session = import_session(sid)

# %%

rv = get_running_speed(session)
# %%
cre_pos_units = get_cre_positive_units(session)
# %%
spk_times = get_spontaneous_spiketimes(session,cre_pos_units)
# %%
tstart,tstop = get_spontaneous_time_stamps(session)
# %%
tmask = (rv['times'] >= tstart) & (rv['times'] < tstop)
rv['values'][tmask]
# %%
tmask.shape
# %%
spk_times
# %%
spk_times.index

# %%
session.get_pupil_data()

# %%
df_running = session.running_speed.copy(deep=True)

# %%

df_running = df_running[(df_running.start_time >= tstart) & (df_running.start_time < tstop)]

# %%
pre = df_running['start_time'].to_numpy()[None, :]       # Shape: (1, M)
post = df_running['end_time'].to_numpy()[None, :]     # Shape: (1, M)

spkt = spk_times.index.to_numpy()[:, None]      # Shape: (N, 1)
# %%
# Sort df1 timings once
sorted_t = np.sort(spk_times.index.to_numpy())

# %%
# Find start and end indices for each interval (inclusive: [pre, post])
left_idx = np.searchsorted(sorted_t, pre, side='left')
right_idx = np.searchsorted(sorted_t, post, side='right')


# %%
plt.plot(rv['times'][tmask],rv['values'][tmask])


# %%
time_bins = np.concatenate([rv['start_times'][tmask] - tstart, rv['end_times'][tmask][-1] - tstart])

### Get firing rates during spontaneous activity trials across inferred network states
presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

# Compute spike counts per presentation, time bin, and unit
histograms = session.presentationwise_spike_counts(
    stimulus_presentation_ids=spontaneous_presentation_id.index.values,
    bin_edges=time_bins,
    unit_ids=cre_pos_units
)
# %%
histograms.values.squeeze().sum(axis=1)
histograms.time_relative_to_stimulus_onset

# %%
plt.scatter(rv['values'][tmask][:-1],histograms.values.squeeze().sum(axis=1))