# %%
import h5py
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

def get_available_areas(session):
    from allen_ephys.data_utils import get_available_probes
    probe_lst = {probe_id : 
        list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
        for probe_id in get_available_probes(sid,data_root=data_path)}
    available_areas = []
    for key,probe_areas in probe_lst.items():        
        available_areas.extend([area for area in probe_areas if area is not None and  "VIS" in area])
    return np.unique(available_areas)

def get_state_activity(sid,state,cre_only=False,select_areas=None):
    activity = []

    with h5py.File(f"notebooks/processed_data/behavior_activity_masks_session_id_{sid}.h5", "r") as f:
        session_areas = list(f.keys())

        if cre_only:
            genotype = f.attrs["genotype"]

        if select_areas is not None:
            selected_areas = [area for area in session_areas if area in select_areas]
        else:
            selected_areas = session_areas

        for area in selected_areas:
            str_group = f[area]
            win_s = str_group["win_s"]
            spk_grp = str_group["spike_counts"]

            stim_grp = spk_grp[stimname]

            spk_cnts = stim_grp[state]
            fr_state = spk_cnts[:].mean(axis=0) / win_s

            if cre_only:
                cre_mask = str_group["masks"]["cre_pos"][:]
                fr_state = fr_state[cre_mask]

            activity.append(fr_state)
    if cre_only:
        return activity, selected_areas, genotype
    else:
        return activity, selected_areas
    
# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

# exclude the following session, it has missing LFP data
exclude_session_id = 840012044
session_ids = session_ids[session_ids != exclude_session_id]

# %%
# How long does each mouse stay in each state?
all_areas = []
for sid in session_ids:
    session = import_session(sid,data_root=data_path,include_lfp=False)
    areas = get_available_areas(session)
    all_areas.extend(areas)
all_areas = np.unique(all_areas)

# %%
# Get fraction of duration of all states per area and session
frac_state_durations = np.zeros((len(all_areas),len(session_ids),3))*np.nan
state_durations = np.zeros((len(all_areas),len(session_ids),3))*np.nan
rec_durations = np.zeros((len(all_areas),len(session_ids)))*np.nan

for sidx,sid in enumerate(session_ids):
    with h5py.File(f"notebooks/processed_data/temp/behavior_activity_masks_session_id_{sid}.h5", "r") as f:
        
        areas = list(f.keys())
        for area in areas:
            areaidx = np.argwhere(area == all_areas)[0][0]
            str_group = f[area]
            win_s = str_group["win_s"]
            states = str_group["masks"]["states"]

            state_duration = np.zeros(3)*np.nan
            for stateidx, statename in enumerate(["high_theta","stationary","running"]):
                state_duration[stateidx] = states[statename][:].sum()*win_s#np.asarray([state[:].sum()*win_s for state in states.values()])
            
            state_durations[areaidx,sidx,:] = state_duration
            rec_durations[areaidx,sidx] = state_duration.sum()
            frac_state_duration = state_duration / np.sum(state_duration)

            frac_state_durations[areaidx,sidx,:] = frac_state_duration

#plt.boxplot()
    
# %%

INCLUDE_LOW_ACTIVITY_UNITS_ONLY = False
RATE_THRESHOLD = 30

CLR_CODE_PER_AREA = False
stim_names = ["spontaneous","natural"]
genotypes = np.asarray(["Pvalb","Sst","Vip"])

# %%

# Scatter plots of all units firing rates divided per stimulus  

fig, axes = plt.subplots(1,len(stim_names),figsize=(3*len(stim_names),3),layout='constrained',sharey=True,sharex=True)

if CLR_CODE_PER_AREA:
    for ax in axes:
        for area in all_areas:
            ax.scatter([],[],label=area,s=1)
else:
    for ax in axes:
        ax.scatter([],[],color='k',s=1)

for sid in session_ids:
    with h5py.File(f"notebooks/processed_data/behavior_activity_masks_session_id_{sid}.h5", "r") as f:
        session_areas = list(f.keys())
        for area in session_areas:
            str_group = f[area]
            win_s = str_group["win_s"]
            spk_grp = str_group["spike_counts"]
            for stimname,ax in zip(stim_names,axes):
                spk_cnts = spk_grp[stimname]
                fr_running = spk_cnts["running"][:].mean(axis=0) / win_s
                fr_stationary = spk_cnts["stationary"][:].mean(axis=0) / win_s

                rate_data = np.column_stack([fr_stationary, fr_running])

                max_rate_per_unit = np.max(rate_data,axis=1)

                if INCLUDE_LOW_ACTIVITY_UNITS_ONLY:
                    rate_data = rate_data[max_rate_per_unit<RATE_THRESHOLD,:]

                if CLR_CODE_PER_AREA:
                    sc = [c for c in ax.collections if c.get_label() == area][0]
                else:
                    sc = ax.collections[0]
                # Get existing (x, y) pairs and stack the new pairs vertically
                existing_offsets = sc.get_offsets()
                new_offsets = rate_data
                sc.set_offsets(np.vstack([existing_offsets, new_offsets]))
maxval = -np.inf
for ax in axes:
    if CLR_CODE_PER_AREA:
        scs = [c for c in ax.collections if c.get_label() == area]
    else:
        scs = ax.collections

    for sc in scs:
        maxval = np.max([maxval,np.max(sc.get_offsets())])

for stimname,ax in zip(stim_names,axes):

    ax.set_xlim([0,maxval*1.1])
    ax.set_ylim([0,maxval*1.1])

    ax.legend()

    ax.plot([0,maxval*1.1],[0,maxval*1.1],color='k')

    ax.set_ylabel("Running State, Firing Rates (spk/s)")
    ax.set_xlabel("Stationary State, Firing Rates (spk/s)")
    ax.set_title(stimname)

# %%
### Histograms of differences in mean activity across states, per stimulus aggregated across brain area  

diffs = [[],[]]

for stimidx, stimname in enumerate(stim_names):

    for sid in session_ids:
        #activity_diff = get_state_activity_difference(sid,INCLUDE_LOW_ACTIVITY_UNITS_ONLY=INCLUDE_LOW_ACTIVITY_UNITS_ONLY)
        frs_running,areas = get_state_activity(sid,"running")
        frs_stationary,_ = get_state_activity(sid,"stationary")

        for areaidx,area in enumerate(areas):
            fr_x_state = frs_stationary[areaidx]
            fr_y_state = frs_running[areaidx]
            rate_data = np.column_stack([fr_x_state, fr_y_state])

            if INCLUDE_LOW_ACTIVITY_UNITS_ONLY:
                max_rate_per_unit = np.max(rate_data,axis=1)
                rate_data = rate_data[max_rate_per_unit<RATE_THRESHOLD,:]

            diffs[stimidx].append(np.diff(rate_data,axis=1))


fig,axes = plt.subplots(1,2,figsize=(2*2,2),layout='constrained',sharey=True)

for diff, ax, stimname in zip(diffs,axes,stim_names):
    data = np.concatenate(diff)
    ax.vlines(data.mean(),0,0.5,color='k',alpha=0.5)
    pval = wilcoxon(data).pvalue
    if pval < 0.05:
        ax.hist(data,bins='auto',density=True,color='limegreen')
    if pval >= 0.05:
        ax.hist(data,bins='auto',density=True,color='indianred')
    ax.set_xlabel(r'$A_{Run.} - A_{Stat.}$')
    ax.set_title(stimname)

axes[0].set_ylabel("Prob. density")
wilcoxon(np.concatenate(diffs[0])),wilcoxon(np.concatenate(diffs[1]))

# %%
### Histograms of differences in mean activity across states, per stimulus and brain area
fig,axes = plt.subplots(len(all_areas),2,figsize=(2*2,len(all_areas)*2),layout='constrained',sharey=True)
pvals = np.zeros((len(all_areas),2))*np.nan
for areaidx,area in enumerate(all_areas):
    diffs = [[],[]]

    for stimidx, stimname in enumerate(stim_names):
        for sid in session_ids:
            frs_running,areas = get_state_activity(sid,"running",select_areas=[area])
            frs_stationary,_ = get_state_activity(sid,"stationary",select_areas=[area])

            if len(frs_running) and len(frs_stationary):
                fr_x_state = frs_stationary[0]
                fr_y_state = frs_running[0]
                rate_data = np.column_stack([fr_x_state, fr_y_state])

                if INCLUDE_LOW_ACTIVITY_UNITS_ONLY:
                    max_rate_per_unit = np.max(rate_data,axis=1)
                    rate_data = rate_data[max_rate_per_unit<RATE_THRESHOLD,:]

                diffs[stimidx].append(np.diff(rate_data,axis=1))

    for stimidx,diff in enumerate(diffs):
        data = np.concatenate(diff)
        pval = wilcoxon(data,alternative="greater").pvalue
        pvals[areaidx,stimidx] = pval

    res = multipletests(pvals.flatten(), alpha=0.05, method='fdr_bh', maxiter=1, is_sorted=False, returnsorted=False)#[0]
    reject_null = res[0]
    reject_null = reject_null.reshape(len(all_areas),len(stim_names))

    for stimidx,(diff, ax) in enumerate(zip(diffs,axes[areaidx])):
        data = np.concatenate(diff)
        ax.vlines(data.mean(),0,0.5,color='k',alpha=0.5)
        
        if reject_null[areaidx,stimidx]:
            ax.hist(data,bins='auto',density=True,color='limegreen')
        else:
            ax.hist(data,bins='auto',density=True,color='indianred')
        ax.set_xlabel(r'$A_{Run.} - A_{Stat.}$')
        
    axes[areaidx,0].set_ylabel(area +"\nProb. density")

for ax,stimname in zip(axes[0,:],stim_names):
    ax.set_title(stimname)


# %%
### Histograms of differences in mean activity across states, per stimulus and genotype
pvals = np.zeros((len(genotypes)+1,2))*np.nan

diffs = [[[] for _ in range(len(stim_names))] for _ in range(len(genotypes) + 1)]
rind = [[[] for _ in range(len(stim_names))] for _ in range(len(genotypes) + 1)]

for stimidx, stimname in enumerate(stim_names):
    for sid in session_ids:
        frs_running,areas,genotype = get_state_activity(sid,"running",cre_only=True)
        frs_stationary,_,_ = get_state_activity(sid,"stationary",cre_only=True)

        genotype = genotype[0].split("-")[0]
        genotypeidx = np.argwhere(genotype == genotypes)[0][0]
        for fr_x_state,fr_y_state in zip(frs_stationary,frs_running):
            rate_data = np.column_stack([fr_x_state, fr_y_state])

            if INCLUDE_LOW_ACTIVITY_UNITS_ONLY:
                max_rate_per_unit = np.max(rate_data,axis=1)
                rate_data = rate_data[max_rate_per_unit<RATE_THRESHOLD,:]

            diffs[genotypeidx][stimidx].append(np.diff(rate_data,axis=1))
            rind[genotypeidx][stimidx].append(np.diff(rate_data,axis=1).flatten()/np.sum(rate_data,axis=1).flatten())

# Get running scores for all cells too
for stimidx, stimname in enumerate(stim_names):
    for sid in session_ids:
        frs_running,areas = get_state_activity(sid,"running")
        frs_stationary,_ = get_state_activity(sid,"stationary")
        for fr_x_state,fr_y_state in zip(frs_stationary,frs_running):
            rate_data = np.column_stack([fr_x_state, fr_y_state])

            if INCLUDE_LOW_ACTIVITY_UNITS_ONLY:
                max_rate_per_unit = np.max(rate_data,axis=1)
                rate_data = rate_data[max_rate_per_unit<RATE_THRESHOLD,:]

            rind[-1][stimidx].append(np.diff(rate_data,axis=1).flatten()/np.sum(rate_data,axis=1).flatten())
            diffs[-1][stimidx].append(np.diff(rate_data,axis=1))

for genotypeidx in range(len(genotypes) + 1):
    for stimidx,diff in enumerate(diffs[genotypeidx]):
        data = np.concatenate(diff)
        pval = wilcoxon(data,alternative="greater").pvalue
        pvals[genotypeidx,stimidx] = pval


reject_null = multipletests(pvals.flatten(), alpha=0.05, method='fdr_bh', maxiter=1, is_sorted=False, returnsorted=False)[0]
reject_null = reject_null.reshape(len(genotypes)+1,len(stim_names))

fig,axes = plt.subplots(len(genotypes),len(stim_names),figsize=(len(stim_names)*2,len(genotypes)*2),layout='constrained')
for genotypeidx, genotype in enumerate(genotypes):
    for stimidx,(diff, ax) in enumerate(zip(diffs[genotypeidx],axes[genotypeidx])):
        data = np.concatenate(diff)
        ax.vlines(data.mean(),0,0.4,color='k',alpha=0.5)
        if reject_null[genotypeidx,stimidx]:
            ax.hist(data,bins='auto',density=True,color='limegreen')
        else:
            ax.hist(data,bins='auto',density=True,color='indianred')
        ax.set_xlabel(r'$A_{Run.} - A_{Stat.}$')
            
    axes[genotypeidx,0].set_ylabel(genotype +"\nProb. density")

for ax,stimname in zip(axes[0,:],stim_names):
    ax.set_title(stimname)

# %%
### Empirical CDF for each genotype across stimuli
fig,axes = plt.subplots(1,len(stim_names),figsize=(len(stim_names)*2.5,2.5),layout='constrained',sharey=True)

for stimidx, stimname in enumerate(stim_names):
    for genotypeidx, genotype in reversed(list(enumerate(np.concatenate([genotypes,["All"]])))):
        data = np.concatenate(rind[genotypeidx][stimidx])
        if reject_null[genotypeidx,stimidx]:
            linestyle = 'solid'
        else:
            linestyle = 'dashed'

        if genotype == 'All':
            axes[stimidx].ecdf(data,label=genotype,color='k',alpha=0.75,linestyle=linestyle)
        else:
            axes[stimidx].ecdf(data,label=genotype,linestyle=linestyle)

    axes[stimidx].set_xlim([-1,1])
    axes[stimidx].set_ylim([0,1])
    axes[stimidx].set_xlabel("Running score")
    axes[stimidx].set_title(stimname)
        
axes[0].legend()
axes[0].set_ylabel('Emp. CDF')

# %%
### Empirical CDF for each stimulus across genotypes

fig,axes = plt.subplots(2,2,figsize=(2*2.5,2*2.5),layout='constrained',sharey=True)

for genotypeidx, genotype in reversed(list(enumerate(np.concatenate([genotypes,["All"]])))):
    for stimidx, stimname in enumerate(stim_names):
        ax_row = genotypeidx // 2
        ax_col = genotypeidx % 2
        data = np.concatenate(rind[genotypeidx][stimidx])
        if reject_null[genotypeidx,stimidx]:
            linestyle = 'solid'
        else:
            linestyle = 'dashed'
        axes[ax_row,ax_col].ecdf(data,label=stimname,linestyle=linestyle)
        axes[ax_row,ax_col].set_xlim([-1,1])
        axes[ax_row,ax_col].set_ylim([0,1])
        axes[ax_row,ax_col].set_xlabel("Running score")
        axes[ax_row,ax_col].set_title(genotype)
            
axes[0,0].legend()
axes[0,0].set_ylabel('Emp. CDF')
axes[1,0].set_ylabel('Emp. CDF')

# %%
