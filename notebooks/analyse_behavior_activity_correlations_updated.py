# %%
import h5py
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_available_areas
from allen_ephys.spike_utils import get_raster
from allen_ephys.optotag_utils import get_cre_positive_units
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import seaborn as sns

params = {
    "OPTO_THRESHOLD": 2,
    "THETA_SPLIT": True,
    "THETA_BAND_NAME": "high_theta",
    "THETA_POWER_THRESHOLD": 100, # [uV]
    "SPEED_THRESHOLD": 0.5, # [cm/s]
    "stimnames": ["spontaneous","natural","gratings"],
    "genotypes": np.asarray(["Pvalb","Sst","Vip"]),
    "INCLUDE_LOW_ACTIVITY_UNITS_ONLY": True,
    "RATE_THRESHOLD": 30,
    "CLR_CODE_PER_AREA": False
}

def get_power(sid,stim,area):
    powers = {}
    with h5py.File(stored_data_path + f"session_id_{sid}.h5", "r") as f:
        stimgrp = f[stim]
        session_areas = [key for key in list(stimgrp.keys()) if not key == "speed"]
        if not area in session_areas:
            return

        str_group = stimgrp[area]

        for band in list(str_group["ave_envelopes"].keys()):
            powers[band] = str_group["ave_envelopes"][band][:]
    return powers

def get_state_activity(sid,stim,select_areas=None,three_state_split=True,cre_unit_ids=None,params=params):
    activity_running = []
    activity_stationary = []

    with h5py.File(stored_data_path + f"session_id_{sid}.h5", "r") as f:
        stimgrp = f[stim]
        
        win_s = f.attrs["win_s"]
        speed = stimgrp["behavior"]["speed"][:]

        session_areas = [key for key in list(stimgrp.keys()) if not key == "speed"]

        if select_areas is not None:
            selected_areas = [area for area in session_areas if area in select_areas]
        else:
            selected_areas = session_areas

        for area in selected_areas:
            str_group = stimgrp[area]

            # Define state masks
            mean_theta = str_group["ave_envelopes"][params["THETA_BAND_NAME"]][:]
            
            if three_state_split:
                is_osc  = mean_theta >= params["THETA_POWER_THRESHOLD"]
                print(np.sum(is_osc)/is_osc.size)
                is_run  = (speed >= params["SPEED_THRESHOLD"]) * ~is_osc
                is_stat = (speed >= -0.5) * (speed < params["SPEED_THRESHOLD"]) * ~is_osc
            else:
                is_run  = (speed >= params["SPEED_THRESHOLD"])
                is_stat = (speed >= -0.5) * (speed < params["SPEED_THRESHOLD"])

            spk_grp = str_group["spike_counts"]
            frs = spk_grp["spike"][:] / win_s

            fr_running = frs[is_run,:].mean(axis=0)
            fr_stationary = frs[is_stat,:].mean(axis=0)

            if cre_unit_ids is not None:
                unitsid = spk_grp["coord_unit_id"][:]
                cre_mask = np.isin(unitsid,cre_unit_ids)
                fr_running = fr_running[cre_mask]
                fr_stationary = fr_stationary[cre_mask]

            activity_running.append(fr_running)
            activity_stationary.append(fr_stationary)

    return activity_running, activity_stationary, selected_areas
    
# %%

stored_data_path = './processed_data/behavior_activity/'
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

exclude_session_id = 840012044 # exclude the session, it has missing LFP data
session_ids = session_ids[session_ids != exclude_session_id]
session_ids = session_ids

palette = sns.color_palette()

# %%
# Get identified cre positive units and all brain areas available at the selected sessions 
all_areas = []
cre_pos_units = {}
# This is a bit slow
for sid in session_ids:
    session = import_session(sid,data_root=data_path,include_lfp=False)
    cre_pos_units[sid] = {}
    cre_pos_units[sid]["unitids"] = get_cre_positive_units(session,OPTO_THRES=params["OPTO_THRESHOLD"])
    cre_pos_units[sid]["genotype"] = sessions[sessions.index == sid].genotype.values[0].split('-')[0]

    areas = get_available_areas(session,sid,data_path)
    all_areas.extend(areas)
all_areas = np.unique(all_areas)


# %%
# Plot distribution of band power per area
BANDS = ["low_theta","high_theta"]
data = [[[[] for _ in range(len(BANDS))] for _ in range(len(params["stimnames"]))] for _ in range(len(all_areas))]

for areaidx,area in enumerate(all_areas):
    for stimidx,stimname in enumerate(params["stimnames"]):
        for sid in session_ids:
            powers = get_power(sid,stimname,area)
            if powers:
                for bandidx, band in enumerate(BANDS):
                    data[areaidx][stimidx][bandidx].extend(powers[band])

# concatenate band powers across sessions
data = [[[np.concatenate(banddata) for banddata in stimdata] for stimdata in areadata] for areadata in data]

for areaidx,area in enumerate(all_areas):
    fig, axes = plt.subplots(1,len(params["stimnames"]),figsize=(3*len(params["stimnames"]),3),layout='constrained',sharey=True,sharex=True)


    for stimidx,stimname in enumerate(params["stimnames"]):
        for bandidx, band in enumerate(BANDS):
            axes[stimidx].hist(data[areaidx][stimidx][bandidx],label=band,bins='auto',density=True,color=palette[bandidx],alpha=.6)
        axes[stimidx].set_xlim([0,400])
        axes[stimidx].legend()
        axes[stimidx].set_xlabel("Band Power [uV]\n" + stimname )
        axes[stimidx].spines[['right', 'top']].set_visible(False)
    axes[1].set_title(area)


# %%
# Scatter plots of all units firing rates divided per stimulus  

fig, axes = plt.subplots(1,len(params["stimnames"]),figsize=(3*len(params["stimnames"]),3),layout='constrained',sharey=True,sharex=True)

if params["CLR_CODE_PER_AREA"]:
    for ax in axes:
        for area in all_areas:
            ax.scatter([],[],label=area,s=1)
else:
    for ax in axes:
        ax.scatter([],[],color='k',s=1)

for ax, stimname in zip(axes, params["stimnames"]):
    for sid in session_ids:
        activity_running, activity_stationary, selected_areas = get_state_activity(sid,stimname,three_state_split=params["THETA_SPLIT"])
        for area, fr_stationary, fr_running in zip(selected_areas,activity_stationary,activity_running):
            # stack rate data into 2 columns
            rate_data = np.column_stack([fr_stationary, fr_running])

            # If we filter out high activity units
            if params["INCLUDE_LOW_ACTIVITY_UNITS_ONLY"]:
                max_rate_per_unit = np.max(rate_data,axis=1)
                rate_data = rate_data[max_rate_per_unit<params["RATE_THRESHOLD"],:]

            if params["CLR_CODE_PER_AREA"]:
                sc = [c for c in ax.collections if c.get_label() == area][0]
            else:
                sc = ax.collections[0]

            # Get existing (x, y) pairs and stack the new pairs vertically
            existing_offsets = sc.get_offsets()
            new_offsets = rate_data
            sc.set_offsets(np.vstack([existing_offsets, new_offsets]))

maxval = -np.inf
for ax in axes:
    if params["CLR_CODE_PER_AREA"]:
        scs = [c for c in ax.collections if c.get_label() == area]
    else:
        scs = ax.collections

    for sc in scs:
        maxval = np.max([maxval,np.max(sc.get_offsets())])

for stimname,ax in zip(params["stimnames"],axes):

    ax.set_xlim([0,maxval*1.1])
    ax.set_ylim([0,maxval*1.1])

    ax.legend()

    ax.plot([0,maxval*1.1],[0,maxval*1.1],color=[0.4,0.4,0.4])

    ax.set_ylabel("Running State, Firing Rates (spk/s)")
    ax.set_xlabel("Stationary State, Firing Rates (spk/s)")
    ax.set_title(stimname)
    ax.spines[['right', 'top']].set_visible(False)
    

    # get the within trial masks

# %%
### Histograms of differences in mean activity across states, per stimulus aggregated across brain area  

data = [[],[],[]]

for stimidx, stimname in enumerate(params["stimnames"]):

    for sid in session_ids:
        frs_running, frs_stationary, selected_areas = get_state_activity(sid,stimname,three_state_split=params["THETA_SPLIT"])
        for areaidx,area in enumerate(selected_areas):
            fr_x_state = frs_stationary[areaidx]
            fr_y_state = frs_running[areaidx]
            rate_data = np.column_stack([fr_x_state, fr_y_state])

            if params["INCLUDE_LOW_ACTIVITY_UNITS_ONLY"]:
                max_rate_per_unit = np.max(rate_data,axis=1)
                rate_data = rate_data[max_rate_per_unit<params["RATE_THRESHOLD"],:]

            if not np.any(data[stimidx]):
                data[stimidx] = rate_data
            else:
                data[stimidx] = np.vstack([data[stimidx],rate_data])

PROPS = {
    'boxprops':{'facecolor':'none'},
}
single_box_width = 0.16
rng = np.random.default_rng()



random_data = data[2]#rng.choice(data[2], size=500, replace=False, p=None, axis=0, shuffle=True)
jitter_noise = np.random.normal(0, single_box_width / 5, random_data.shape)
jitter_noise = np.clip(jitter_noise,-single_box_width/2.5,single_box_width/2.5)
x_jitter = np.arange(random_data.shape[1]) + jitter_noise

ax = plt.gca()
for stateidx in range(random_data.shape[1]):
    ax.scatter(x_jitter[:,stateidx], random_data[:,stateidx], color=palette[stateidx],
               alpha=0.6, s=2, zorder=3)

ax.spines[['right', 'top']].set_visible(False)

sns.boxplot(data=data[2],width=single_box_width,showfliers=False,**PROPS)

plt.xticks([0,1],labels=['Stationary','Running'])
plt.ylabel('Mean activity (spk/s)')
"""
fig,axes = plt.subplots(1,3,figsize=(3*2,2),layout='constrained',sharey=True)

for stimdata, ax, stimname in zip(data,axes,params["stimnames"]):

    ax.vlines(data.mean(),0,0.5,color='k',alpha=0.5)
    pval = wilcoxon(data).pvalue
    if pval < 0.05:
        ax.hist(data,bins='auto',density=True,color='limegreen')
    if pval >= 0.05:
        ax.hist(data,bins='auto',density=True,color='indianred')
    ax.set_xlabel(r'$A_{Run.} - A_{Stat.}$')
    ax.set_title(stimname)

    ax.set_xlim([-20,20])

axes[0].set_ylabel("Prob. density")
"""


# %%
### Histograms of differences in mean activity across states, per stimulus and genotype

def get_genotype_specific_rates(three_state_split=True):
    genotypes = np.asarray(["Pvalb","Sst","Vip","All"])
    data = [[[] for _ in range(len(params["stimnames"]))] for _ in range(len(genotypes))]

    for stimidx, stimname in enumerate(params["stimnames"]):

        for sid in session_ids:
            # First get all cre positive units firing rates
            genotype = cre_pos_units[sid]["genotype"]
            genotypeidx = np.argwhere(genotypes == genotype)[0][0]
            cre_unit_ids = cre_pos_units[sid]["unitids"]
            frs_running, frs_stationary, selected_areas = get_state_activity(sid,stimname,cre_unit_ids=cre_unit_ids,three_state_split=three_state_split)
            for areaidx,area in enumerate(selected_areas):
                fr_x_state = frs_stationary[areaidx]
                fr_y_state = frs_running[areaidx]
                rate_data = np.column_stack([fr_x_state, fr_y_state])

                if params["INCLUDE_LOW_ACTIVITY_UNITS_ONLY"]:
                    max_rate_per_unit = np.max(rate_data,axis=1)
                    rate_data = rate_data[max_rate_per_unit<params["RATE_THRESHOLD"],:]

                if not np.any(data[genotypeidx][stimidx]):
                    data[genotypeidx][stimidx] = rate_data
                else:
                    data[genotypeidx][stimidx] = np.vstack([data[genotypeidx][stimidx],rate_data])

                    genotype = cre_pos_units[sid]["genotype"]

            # Take all units' firing rates
            genotypeidx = len(genotypes) - 1
            frs_running, frs_stationary, selected_areas = get_state_activity(sid,stimname,three_state_split=three_state_split)
            for areaidx,area in enumerate(selected_areas):
                fr_x_state = frs_stationary[areaidx]
                fr_y_state = frs_running[areaidx]
                rate_data = np.column_stack([fr_x_state, fr_y_state])

                if params["INCLUDE_LOW_ACTIVITY_UNITS_ONLY"]:
                    max_rate_per_unit = np.max(rate_data,axis=1)
                    rate_data = rate_data[max_rate_per_unit<params["RATE_THRESHOLD"],:]

                if not np.any(data[genotypeidx][stimidx]):
                    data[genotypeidx][stimidx] = rate_data
                else:
                    data[genotypeidx][stimidx] = np.vstack([data[genotypeidx][stimidx],rate_data])

    return genotypes, data

# %%
plt_genotype_hist = False

for three_state_split in [False,True]:
    genotypes, data = get_genotype_specific_rates(three_state_split=three_state_split)
    # For each unit, compute running score: A_run - A_stat. / (A_run + A_stat.)
    running_scores = [[[] for _ in range(len(params["stimnames"]))] for _ in range(len(genotypes))]
    for genotypeidx, genotypedata in enumerate(data):
        for stimidx, rate_data in enumerate(genotypedata):
            running_scores[genotypeidx][stimidx] = np.diff(rate_data,axis=1).flatten()/np.sum(rate_data,axis=1).flatten()


    # Compute pvalues using Wilcoxon
    pvals = np.zeros((len(genotypes),len(params["stimnames"])))*np.nan
    for genotypeidx, genotypedata in enumerate(data):
        for stimidx, rate_data in enumerate(genotypedata):
            diffs = np.diff(rate_data,axis=1)
            pval = wilcoxon(diffs,alternative="greater").pvalue
            pvals[genotypeidx,stimidx] = pval


    reject_null = multipletests(pvals.flatten(), alpha=0.05, method='fdr_bh', maxiter=1, is_sorted=False, returnsorted=False)[0]
    reject_null = reject_null.reshape(len(genotypes),len(params["stimnames"]))

    if plt_genotype_hist:
        fig,axes = plt.subplots(len(genotypes),len(params["stimnames"]),figsize=(len(params["stimnames"])*2,len(genotypes)*2),layout='constrained')
        for genotypeidx, genotype in enumerate(genotypes):
            for stimidx,(rate_data, ax) in enumerate(zip(data[genotypeidx],axes[genotypeidx])):
                diff = np.diff(rate_data,axis=1)
                ax.vlines(diff.mean(),0,0.4,color='k',alpha=0.5)
                if reject_null[genotypeidx,stimidx]:
                    ax.hist(diff,bins='auto',density=True,color='limegreen')
                else:
                    ax.hist(diff,bins='auto',density=True,color='indianred')
                ax.set_xlabel(r'$A_{Run.} - A_{Stat.}$')
                ax.spines[['right', 'top']].set_visible(False)
                    
            axes[genotypeidx,0].set_ylabel(genotype +"\nProb. density")

        for ax,stimname in zip(axes[0,:],params["stimnames"]):
            ax.set_title(stimname)


    ### Empirical CDF for each genotype across stimuli
    fig,axes = plt.subplots(1,len(params["stimnames"]),figsize=(len(params["stimnames"])*2.5,2.5),layout='constrained',sharey=True)

    for stimidx, (stimname,ax) in enumerate(zip(params["stimnames"],axes)):
        for genotypeidx, genotype in reversed(list(enumerate(genotypes))):
            if reject_null[genotypeidx,stimidx]:
                linestyle = 'solid'
            else:
                linestyle = 'dashed'

            if genotype == 'All':
                ax.ecdf(running_scores[genotypeidx][stimidx],label=genotype,color='k',alpha=0.75,linestyle=linestyle)
            else:
                ax.ecdf(running_scores[genotypeidx][stimidx],label=genotype,linestyle=linestyle)

        ax.set_xlim([-1,1])
        ax.set_ylim([0,1])
        ax.set_xlabel("Running score")
        ax.set_title(stimname)
        ax.spines[['right', 'top']].set_visible(False)
            
    axes[0].legend()
    axes[0].set_ylabel('Emp. CDF')
# %%
