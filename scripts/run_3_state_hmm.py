import pandas as pd
import numpy as np
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes, get_spontaneous_time_stamps
from hmmlearn import hmm
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
from einops import rearrange
import h5py
import os

def band_envelopes(x, out_fs=100):
    """x: 1-D LFP for the whole recording. Returns (n_bands, n_time) at out_fs."""
    out = []
    for sos in SOS.values():
        env = np.abs(hilbert(sosfiltfilt(sos, x, axis=0)))        # filter the continuous trace first
        out.append(resample_poly(env, int(out_fs), int(FS)))  # anti-aliased downsample (my choice)
    return np.stack(out)

data_path = "/Users/movitz/DATA2/allen_ecephys_cache"

log_data = False
sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

FS = 1250.0 # Sampling frequency of LFP
FS_OUT = 100 # Targeted subsampled frequency

BANDS = {"theta": (3, 8), "beta": (10, 30), "lgamma": (30, 50), "hgamma": (50, 80)}
SOS = {k: butter(11, v, btype="bandpass", fs=FS, output="sos",analog=False) for k, v in BANDS.items()}


for sidx, sid in enumerate(session_ids):
    print(f"Running session id {sid}, session {sidx+1} of {len(session_ids)}")
    session = import_session(sid,data_root=data_path)

    # Get dict. of available brain areas and their probes for this session
    probe_lst = {probe_id : 
        list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
        for probe_id in get_available_probes(sid,data_root=data_path)}

    # Get VISp probe if multiple available
    probe_id = None
    for key, values in probe_lst.items():
        if 'VISp' in values:
            probe_id = key
    # If session does not contain probe with VISp data, jump to next session
    if probe_id is None:
        continue

    lfp_sampling_rate = session.probes.lfp_sampling_rate[probe_id] # keeping track of sampling rate
    FS = lfp_sampling_rate
    # get LFP
    lfp = get_lfp(session,probe_id)

    # Slice to spontaneous activity
    lfp_slice = slice_lfp_by_time(session,lfp)

    # Slice to VISp channels
    lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)
    # subsample every 4th channel
    lfp_visp = lfp_visp[:,::4]

    # Exctract envelops of each band, these will be our features/observations
    feats = band_envelopes(lfp_visp,out_fs=FS_OUT)

    # Get new timestamps
    t_feats = lfp_visp.time.values[0] + np.arange(feats.shape[1])*(1/FS_OUT)

    # Because lfp_visp contains activity shortly before and after the spontaneous trial, remove pre and post durations
    tstart,tstop = get_spontaneous_time_stamps(session)
    mask = (t_feats>=tstart) & (t_feats < tstop)
    feats = feats[:,mask,:]
    t_feats = t_feats[mask]

    # rearrange from (band,time,channel) to (time, band, channel)
    feats_rearr = rearrange(feats, 'b t c -> t b c')

    # Z-score
    input_signals = (feats_rearr - feats_rearr.mean(axis=0,keepdims=True)) / feats_rearr.std(axis=0,keepdims=True)
    # concatenate bands and channels for the HMM model
    input_signals = rearrange(input_signals, 't b c -> t (b c)')
    
    # Fit Gaussian HMM
    n_states = 3
    hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
    hmm_model.fit(input_signals)

    # Infer states
    Z = hmm_model.predict(input_signals)

    # Z-score of "power" using shape (time, band, channel)
    z_score_power = (feats_rearr - feats_rearr.mean(axis=0,keepdims=True)) / feats_rearr.std(axis=0,keepdims=True)

    nch = lfp_visp.shape[1]
    z_score_state_power_band = np.zeros((n_states,len(BANDS),nch))
    state_power_band = np.zeros((n_states,len(BANDS),nch))
    for band in range(len(BANDS)):
        for state in range(n_states):
            state_power_band = z_score_power[Z == state,band,:]
            z_score_state_power_band[state,band,:] = state_power_band.mean(axis=0)

            state_power_band[state,band,:] = feats_rearr[Z == state,band,:].mean(axis=0)

    theta_to_gamma_ratio = (state_power_band[:,0,:]/state_power_band[:,-1,:]).mean(axis=1)
    states = np.argsort(theta_to_gamma_ratio)


    #low_state = np.argmax(hmm_model.means_[:,:nch].mean(axis=1))
    #high_state = np.argmax(hmm_model.means_[:,2*nch:].mean(axis=1))
    #intermediate_state = np.setdiff1d(np.arange(3),np.asarray([low_state,high_state]))[0]
    low_state = states[-1] # highest theta to gamma ratio
    high_state = states[0] # lowest theta to gamma ratio
    intermediate_state = states[1]

    stateidx = np.asarray([low_state,intermediate_state,high_state])

    state_dict = {'low_state': low_state, 'intermediate_state': intermediate_state, 'high_state': high_state}
    os.makedirs("./processed_data",exist_ok=True)
    with h5py.File("./processed_data/hmm_data.h5", "a") as f:
        grp = f.create_group(f"session_{sid}")
        grp_hmm = grp.create_group("hmm_model")

        grp_hmm.attrs["model_type"] = "GaussianHMM"

        # Save learned NumPy arrays as datasets
        grp_hmm.create_dataset("startprob_", data=hmm_model.startprob_)
        grp_hmm.create_dataset("transmat_", data=hmm_model.transmat_)
        grp_hmm.create_dataset("means_", data=hmm_model.means_)
        grp_hmm.create_dataset("covars_", data=hmm_model.covars_)

        # Save hyperparameters as HDF5 attributes
        grp_hmm.attrs["n_components"] = hmm_model.n_components
        grp_hmm.attrs["covariance_type"] = hmm_model.covariance_type

        grp.create_dataset("inferred_states", data=Z)
        grp.create_dataset("state_time",data=t_feats)
        grp.create_dataset("z_scored_power_per_band", data=z_score_state_power_band)
        grp.create_dataset("state_power_per_band", data=state_power_band)

        grp.attrs.update(state_dict)
        grp.attrs.update(BANDS)
        grp.attrs["FS_OUT"] = FS_OUT
        grp.attrs["FS_LFP"] = FS