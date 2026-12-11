# %%
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_available_areas, get_lfp, get_envelopes
import os, h5py


data_path = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

params = {
"win_s": 0.5,
"BANDS": {"ltheta": (2, 6), "htheta": (3, 8), "wide_theta": (2,8), "beta": (10, 30), "lgamma": (30, 50), "hgamma": (50, 80)},
"stimnames": ["spontaneous","natural","gratings"] 
}


# %%
saveto_folder = "./processed_data/behavior_activity_new/"
os.makedirs(saveto_folder,exist_ok=True)
for sidx, session_id in enumerate(session_ids):
    session = import_session(session_id,data_root=data_path,include_lfp=True)
    area_acronyms = get_available_areas(session,session_id,data_path)
    stim = session.stimulus_presentations

    with h5py.File(saveto_folder + f"session_id_{session_id}.h5", "w") as f:
        f.attrs["win_s"] = params["win_s"]
        f.attrs["stimnames"] = params["stimnames"]
        f.attrs.update(params["BANDS"])

    for stimidx, stimname in enumerate(params["stimnames"]):
        ### Get stimulus presentation information
        if stimname == 'gratings':
            g = stim[stim.stimulus_name == "drifting_gratings_75_repeats"]
            g = g[g.orientation != "null"]
            dur = (g.stop_time - g.start_time).median()
        elif stimname == 'spontaneous':
            g = stim[stim.stimulus_name == "spontaneous"]
            g = g[g.duration == np.max(g.duration.values)]
            dur = (g.stop_time - g.start_time).median()
        elif stimname == 'natural':
            g = stim[stim.stimulus_name == "natural_movie_one_more_repeats"]
            g = g[g["frame"] == 0] # Select only start of each movie repeat as presentation id
            dur = 30 # each movie repeat is 30 s long

        ### Get bin edges aligned to stim. onset
        bin_edges = np.arange(dur//params["win_s"] + 1)*params["win_s"]

        ### Compute running within stimulus presenation
        run = session.running_speed
        run_mid = ((run.start_time + run.end_time) / 2).values

        #  First, compute all time masks
        within_trial_masks = []
        velocity_trials = []
        for t0_trial in g.start_time:
            # Get the masks for each stimulus trial
            mask = (run.end_time.values >= t0_trial) * (run.start_time.values < t0_trial + bin_edges[-1])
            velocity_trials.append(run.velocity[mask])
            # get the within trial masks
            run_mid_slc = run_mid[mask]
            masks = [(run_mid_slc >= t0_trial + t0_bin_start) * (run_mid_slc < t0_trial + t0_bin_stop) for t0_bin_start, t0_bin_stop in zip(bin_edges[:-1],bin_edges[1:])]
            within_trial_masks.append(masks)

        # Compute mean speed across each trial and bin
        trial_speed = np.stack([
            np.column_stack([np.nanmean(trial_velocity[mask]) for mask in trial_masks])
            for trial_masks,trial_velocity in zip(within_trial_masks,velocity_trials)])
        trial_speed = trial_speed.squeeze(1)

        ### Same for pupil data
        pupil = session.get_screen_gaze_data()

        pupil_time = pupil.index.values
        pupil_size = pupil.raw_pupil_area.values

        within_trial_masks = []
        pupil_size_trials = []
        for t0_trial in g.start_time:
            # Get the masks for each stimulus trial
            mask = (pupil_time >= t0_trial) * (pupil_time < t0_trial + bin_edges[-1])
            pupil_size_trials.append(pupil_size[mask])
            # get the within trial masks
            pupil_time_slc = pupil_time[mask]
            masks = [(pupil_time_slc >= t0_trial + t0_bin_start) * (pupil_time_slc < t0_trial + t0_bin_stop) for t0_bin_start, t0_bin_stop in zip(bin_edges[:-1],bin_edges[1:])]
            within_trial_masks.append(masks)

        # Compute mean speed across each trial and bin
        trial_pupil_area = np.stack([
            np.column_stack([np.nanmean(trial_pupil[mask]) for mask in trial_masks])
            for trial_masks,trial_pupil in zip(within_trial_masks,pupil_size_trials)])
        trial_pupil_area = trial_pupil_area.squeeze(1)

        # Store running within the stimulus presentations
        with h5py.File(saveto_folder + f"session_id_{session_id}.h5", "a") as f:
            stimgrp = f.create_group(stimname)
            bhrgrp = stimgrp.create_group("behavior")
            bhrgrp.create_dataset(name="speed",data=trial_speed)
            bhrgrp.create_dataset(name="pupil",data=trial_pupil_area)

        for areaidx, area in enumerate(area_acronyms):
            print(f"Session {sidx+1} of {len(session_ids)}, stimtype {stimidx+1} of {len(params['stimnames'])}, area {areaidx+1} of {len(area_acronyms)}")

            # Get LFP from middle channel in the probe with most channels within designated area
            lfp,fs,probe_id = get_lfp(session,area,return_with_probe_id=True)
            powers = get_envelopes(lfp,fs,params["BANDS"])

            # Compute spike count in each bin for all units within area
            units = session.units[session.units.structure_acronym.str.match(area)]
            # spike count per trial per unit
            cnt = session.presentationwise_spike_counts(
                    bin_edges=bin_edges,
                    stimulus_presentation_ids=g.index,
                    unit_ids=units.index.values)

            ### For each band, compute average envelope in each time bin
            #  First, compute all time masks once, as it is quite slow and reuseable across bands
            within_trials_masks = []
            trial_masks = []
            for t0_trial in g.start_time:
                # Get the masks for each stimulus trial
                mask = (lfp.time.values >= t0_trial) * (lfp.time.values < t0_trial + bin_edges[-1])
                trial_masks.append(mask)
                # get the within trial masks
                lfp_time_slc = lfp.time.values[mask]
                masks = [(lfp_time_slc >= t0_trial + t0_bin_start) * (lfp_time_slc < t0_trial + t0_bin_stop) for t0_bin_start, t0_bin_stop in zip(bin_edges[:-1],bin_edges[1:])]
                within_trials_masks.append(masks)
            
            # Compute average envelopes
            mean_powers = {}
            for bandname, env in powers.items():
                mean_env = np.stack([
                    np.column_stack([np.nanmean(env[trial_mask][with_trial_mask]) for with_trial_mask in within_trial_masks])
                    for within_trial_masks, trial_mask in zip(within_trials_masks,trial_masks)])
                mean_env = mean_env.squeeze(1)
                mean_powers[bandname] = mean_env

            # Store data
            with h5py.File(saveto_folder + f"session_id_{session_id}.h5", "a") as f:
                stimgrp = f[stimname]
                areagrp = stimgrp.create_group(area)

                areagrp.attrs["probe_id"] = probe_id
                areagrp.attrs["selected_channel"] = "middle"

                pwrgrp = areagrp.create_group("ave_envelopes")
                for bandname,mean_env in mean_powers.items():
                    pwrgrp.create_dataset(name=bandname,data=mean_env)
                
                spk_grp = areagrp.create_group("spike_counts")

                # 1. Save spike counts as dataset
                spk_dset = spk_grp.create_dataset("spike", data=cnt.values)
                
                # 2. Save dimension names and attributes
                spk_dset.attrs["dims"] = list(cnt.dims)
                for k, v in cnt.attrs.items():
                    spk_dset.attrs[k] = v
                    
                # 3. Save each coordinate as its own dataset
                for coord_name, coord_val in cnt.coords.items():
                    spk_grp.create_dataset(f"coord_{coord_name}", data=coord_val.values)

# %%
