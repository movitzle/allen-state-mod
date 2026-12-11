import numpy as np
import xarray as xr

def optotagging_spike_counts(bin_edges, trials, session, units):
    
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

def get_cre_positive_units(session,OPTO_THRES = 2):

    
    columns = ['stimulus_name', 'duration','level']

    session.optogenetic_stimulation_epochs.drop_duplicates(columns).sort_values(by=columns).drop(columns=['start_time','stop_time'])

    time_resolution = 0.0005 # 0.5 ms bins

    bin_edges = np.arange(-0.01, 0.025, time_resolution)

    trials = session.optogenetic_stimulation_epochs[(session.optogenetic_stimulation_epochs.duration > 0.009) & \
                                                    (session.optogenetic_stimulation_epochs.duration < 0.02)]

    units = session.units

    da = optotagging_spike_counts(bin_edges, trials, session, units)

    baseline = da.sel(time_relative_to_stimulus_onset=slice(-0.01,-0.002))

    baseline_rate = baseline.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008

    evoked = da.sel(time_relative_to_stimulus_onset=slice(0.001,0.009))

    evoked_rate = evoked.sum(dim='time_relative_to_stimulus_onset').mean(dim='trial_id') / 0.008

    # threshold for optotagging: evoked / (baseline + 1) > threshold
    cre_pos_units = da.unit_id[(evoked_rate / (baseline_rate + 1)) > OPTO_THRES].values

    return cre_pos_units