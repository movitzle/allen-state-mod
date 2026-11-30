import xarray as xr
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session
import os
import h5py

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

data_path = "/Users/movitz/DATA2/allen_ecephys_cache"

sessions = get_sessions(data_root=data_path)
#session_ids = get_session_ids(data_root=data_path)

with h5py.File("./processed_data/hmm_data.h5", "r") as f:
    session_ids = list(f.keys())
    session_ids = [int(str.split("_")[1]) for str in session_ids]

# threshold for optotagging: evoked / (baseline + 1) > threshold
OPTO_THRES = 2

columns = ['stimulus_name', 'duration','level']

for sidx, sid in enumerate(session_ids):
    print(f"Running session id {sid}, session {sidx+1} of {len(session_ids)}")

    # Get some meta data
    if "Pvalb" in sessions[sessions.index==sid].genotype.values[0]:
        Cre_type = "Pvalb"
    elif "Sst" in sessions[sessions.index==sid].genotype.values[0]:
        Cre_type = "Sst"
    elif "Vip" in sessions[sessions.index==sid].genotype.values[0]:
        Cre_type = "Vip"
    else:
        Cre_type = "wt"
    age = sessions[sessions.index==sid].age_in_days.values[0]
    sex = sessions[sessions.index==sid].sex.values[0]

    # import session
    session = import_session(sid,data_root=data_path)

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

    ### Get firing rates during spontaneous activity trials across inferred network states
    presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
    spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

    spk_times = session.presentationwise_spike_times(
        stimulus_presentation_ids=spontaneous_presentation_id.index.values,
        unit_ids=cre_pos_units
    )

    with h5py.File("./processed_data/hmm_data.h5", "r") as f:
        session_data = f[f"session_{sid}"]

        inferred_states = session_data["inferred_states"][:]

        z_scored_power_per_band = session_data["z_scored_power_per_band"][:]

        state_idx = {"low_state": session_data.attrs["low_state"],"intermediate_state": session_data.attrs["intermediate_state"],"high_state": session_data.attrs["high_state"]}

        n_states = session_data["hmm_model"].attrs["n_components"]

        state_time = session_data["state_time"][:]

        FS_OUT = session_data.attrs['FS_OUT']

    fr_rates = np.zeros((n_states,len(cre_pos_units)))
    for unitidx, unit in enumerate(cre_pos_units):
        # Find hidden state time bin of each spike 
        digitized = np.digitize(spk_times[spk_times.unit_id == unit].index.values, state_time) - 1
        # Count number of spikes within each state, divide by time spent in each state -> Firing rate per state
        fr_rates[:,unitidx] = np.bincount(inferred_states[digitized]) / (np.bincount(inferred_states) / FS_OUT)

    os.makedirs("./processed_data",exist_ok=True)
    with h5py.File("./processed_data/opto_tag_data.h5", "a") as f:
        grp = f.create_group(f"session_{sid}")

        grp.create_dataset("cre_pos_units", data=cre_pos_units)
        rate_grp = grp.create_group("firing_rates")
        # Save learned NumPy arrays as datasets
        rate_grp.create_dataset("low_state", data=fr_rates[state_idx["low_state"],:])
        rate_grp.create_dataset("intermediate_state", data=fr_rates[state_idx["intermediate_state"],:])
        rate_grp.create_dataset("high_state", data=fr_rates[state_idx["high_state"],:])

        grp.attrs["opto_tag_threshold"] = OPTO_THRES
        grp.attrs["opto_tag_method"] = "15 ms"

        grp.attrs["cre-type"] = Cre_type
        grp.attrs["sex"] = sex
        grp.attrs["age"] = age
