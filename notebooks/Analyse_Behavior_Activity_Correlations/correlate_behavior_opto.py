# %%
import pandas as pd
import numpy as np
import xarray as xr
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_running_speed, get_spontaneous_time_stamps
import matplotlib.pyplot as plt 
import pandas as pd
import seaborn as sns
# %%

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
data_path = "/Users/movitz/DATA2/allen_ecephys_cache"
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

# %%

running_threshold = 2

# %%
agg_data = {'Pvalb': {'stationary': np.asarray([]), 'running': np.asarray([])}}
agg_data['Sst'] = {'stationary': np.asarray([]), 'running': np.asarray([])}
agg_data['Vip'] = {'stationary': np.asarray([]), 'running': np.asarray([])}

for sid in session_ids:
    session = import_session(sid,data_root=data_path)

    genotype = sessions[sessions.index==sid].genotype.values[0]
    # Get some meta data
    if "Pvalb" in genotype:
        Cre_type = "Pvalb"
    elif "Sst" in genotype:
        Cre_type = "Sst"
    elif "Vip" in genotype:
        Cre_type = "Vip"
    else:
        Cre_type = "wt"

    if Cre_type == "wt":
        continue

    rv = get_running_speed(session)

    tstart,tstop = get_spontaneous_time_stamps(session)
    tmask = (rv['start_time'] >= tstart) & (rv['mid_time'] < tstop)

    rv = rv[tmask]
    
    bins = np.asarray([0,running_threshold])
    binned_running = np.digitize(rv.velocity,bins=bins) - 1

    cre_pos_units = get_cre_positive_units(session)
    visp_cre_pos_units = session.units[(np.isin(session.units.index.values,cre_pos_units)) & (session.units.structure_acronym == "VISp")].index.values
    print(f"Number of detected Cre units: {len(cre_pos_units)}")

    #spk_times = get_spontaneous_spiketimes(session,cre_pos_units)
    time_bins = np.concatenate([rv['start_time'] - tstart, np.asarray([tstop - tstart])])

    ### Get firing rates during spontaneous activity trials across inferred network states
    presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
    spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

    # Compute spike counts per presentation, time bin, and unit
    histograms = session.presentationwise_spike_counts(
        stimulus_presentation_ids=spontaneous_presentation_id.index.values,
        bin_edges=time_bins,
        unit_ids=visp_cre_pos_units
    )

    # Convert counts to firing rate (Hz) by dividing by bin duration
    bin_durations = np.diff(time_bins)
    firing_rates = histograms.squeeze() / bin_durations.reshape(-1,1)

    stationary_firing = firing_rates[binned_running==0,:].mean(axis=0)
    running_firing = firing_rates[binned_running==1,:].mean(axis=0)

    agg_data[Cre_type]['stationary'] = np.concatenate([agg_data[Cre_type]['stationary'],stationary_firing])
    agg_data[Cre_type]['running'] = np.concatenate([agg_data[Cre_type]['running'],running_firing])


# %%
from scipy.stats import ks_2samp

for cre_type in agg_data.keys():
    res = ks_2samp(agg_data[cre_type]['running'],agg_data[cre_type]['stationary'],alternative='two-sided')
    plt.figure()
    plt.violinplot([agg_data[cre_type]['stationary'],agg_data[cre_type]['running']],positions=[0,1],showmeans=True,showextrema=True)
    plt.xticks([0,1],labels=['stationary','running'])
    plt.title(f"{cre_type}, p-value = {res.pvalue:.3f}")
    print(cre_type, res)

# %%
for cre_type in agg_data.keys():
    plt.figure()
    maxval = np.max(np.concatenate([agg_data[cre_type]['stationary'],agg_data[cre_type]['running']]))
    plt.plot([0,maxval],[0,maxval],color='k')

    plt.scatter(agg_data[cre_type]['stationary'],agg_data[cre_type]['running'])
    plt.title(cre_type)
# %%



agg_data_all = {'stationary': np.asarray([]),'running': np.asarray([])}
for sidx, sid in enumerate(session_ids):
    print(f"Session {sidx+1} of {len(session_ids)}")
    session = import_session(sid,data_root=data_path)

    rv = get_running_speed(session)

    tstart,tstop = get_spontaneous_time_stamps(session)
    tmask = (rv['start_time'] >= tstart) & (rv['mid_time'] < tstop)

    rv = rv[tmask]
    
    bins = np.asarray([0,running_threshold])
    binned_running = np.digitize(rv.velocity,bins=bins) - 1

    #spk_times = get_spontaneous_spiketimes(session,cre_pos_units)
    time_bins = np.concatenate([rv['start_time'] - tstart, np.asarray([tstop - tstart])])

    ### Get firing rates during spontaneous activity trials across inferred network states
    presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
    spontaneous_presentation_id = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

    # Compute spike counts per presentation, time bin, and unit
    histograms = session.presentationwise_spike_counts(
        stimulus_presentation_ids=spontaneous_presentation_id.index.values,
        bin_edges=time_bins,
        unit_ids=session.units[session.units.structure_acronym == "VISp"].index.values
    )

    # Convert counts to firing rate (Hz) by dividing by bin duration
    bin_durations = np.diff(time_bins)
    firing_rates = histograms.squeeze() / bin_durations.reshape(-1,1)

    stationary_firing = firing_rates[binned_running==0,:].mean(axis=0)
    running_firing = firing_rates[binned_running==1,:].mean(axis=0)

    agg_data_all['stationary'] = np.concatenate([agg_data_all['stationary'],stationary_firing])
    agg_data_all['running'] = np.concatenate([agg_data_all['running'],running_firing])
# %%
# %%
res = ks_2samp(agg_data_all['running'],agg_data_all['stationary'],alternative='two-sided')
plt.figure()
plt.violinplot([agg_data_all['stationary'],agg_data_all['running']],positions=[0,1],showmeans=True,showextrema=True)
plt.xticks([0,1],labels=['stationary','running'])
plt.title(f"All units, p-value = {res.pvalue:.3f}")
print(res)
# %%
agg_data_all['stationary'].mean(),agg_data_all['running'].mean()
# %%
maxval = np.max(np.concatenate([agg_data_all['stationary'],agg_data_all['running']]))
plt.plot([0,maxval],[0,maxval],color='k')

plt.scatter(agg_data_all['stationary'],agg_data_all['running'])
plt.title('All VISp units')

# %%
