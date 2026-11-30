import pandas as pd
import numpy as np
import os
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes, get_spontaneous_time_stamps
from hmmlearn import hmm
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
from einops import rearrange

def band_envelopes(x, out_fs=100):
    """x: 1-D LFP for the whole recording. Returns (n_bands, n_time) at out_fs."""
    out = []
    for sos in SOS.values():
        env = np.abs(hilbert(sosfiltfilt(sos, x, axis=0)))        # filter the continuous trace first
        print(env.shape)
        out.append(resample_poly(env, int(out_fs), int(FS)))  # anti-aliased downsample (my choice)
    return np.stack(out)

log_data = False
sessions = get_sessions()
session_ids = get_session_ids()

sid = session_ids[7]

for sid in session_ids:
    session = import_session(sid)

    probe_lst = {probe_id : 
        list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
        for probe_id in get_available_probes(sid)}


    # Get VISp probe if multiple available
    probe_id = None
    for key, values in probe_lst.items():
        if 'VISp' in values:
            probe_id = key

    # get LFP
    lfp = get_lfp(session,probe_id)

    # Slice to spontaneous activity
    lfp_slice = slice_lfp_by_time(session,lfp)

    # Slice to VISp channels
    lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)
    # subsample every 4th channel
    lfp_visp = lfp_visp[:,::4]

    FS = 1250.0
    BANDS = {"theta": (3, 8), "beta": (10, 30), "lgamma": (30, 50), "hgamma": (50, 80)}
    SOS = {k: butter(11, v, btype="bandpass", fs=FS, output="sos",analog=False) for k, v in BANDS.items()}  # order 4: my choice

    FS_OUT = 100
    feats = band_envelopes(lfp_visp,out_fs=FS_OUT)

    # Get new timestamps
    t_feats = lfp_visp.time.values[0] + np.arange(feats.shape[1])*(1/FS_OUT)

    # Because lfp_visp contains activity shortly before and after the spontaneous trial, remove pre and post durations
    tstart,tstop = get_spontaneous_time_stamps(session)
    mask = (t_feats>=tstart) & (t_feats < tstop)
    feats = feats[:,mask,:]

    # rearrange from (band,time,channel) to (time, band, channel)
    feats_rearr = rearrange(feats, 'b t c -> t b c')

    # Z-score
    input_signals = (feats_rearr - feats_rearr.mean(axis=0,keepdims=True)) / feats_rearr.std(axis=0,keepdims=True)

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

    for band in range(len(BANDS)):
        for state in range(n_states):
            state_power_band = z_score_power[Z == state,band,:]
            z_score_state_power_band[state,band,:] = state_power_band.mean(axis=0)
