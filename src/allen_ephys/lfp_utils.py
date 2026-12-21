import numpy as np
from allen_ephys.signal_processing_utils import filter_bands, hilbert_transform, compute_wavelet_transform
def get_lfp(session,structure_acronym = "VISp",select_ch_idx=None,pLFP_params=None,timeinterval=None,return_with_probe_id=False):
    # Pick a probe/area, e.g. VISp
    ch = session.channels
    ch_area = ch[ch.structure_acronym == structure_acronym]
    probe_id = ch_area.probe_id.mode()[0] # select probe with most channels within the structure, if ties select the first one
    # Get all channels within the structure and probe
    channel_ids = session.channels[(session.channels.probe_id == probe_id) & \
                          (session.channels.structure_acronym.isin([structure_acronym]))].index.values
    
    # xarray (time, channel), ~1250 Hz
    # Don't select time yet, compute mean env. over entire session first, then select time interval if specified
    lfp = session.get_lfp(probe_id).sel(channel=slice(np.min(channel_ids), 
                                                      np.max(channel_ids)))
    fs = session.probes.lfp_sampling_rate[probe_id]

    if select_ch_idx is not None:
        lfp = lfp[:,select_ch_idx]
        print(f"Selected channel index {select_ch_idx}")
    elif pLFP_params is not None:
        pLFP_band = pLFP_params['pLFP_band']
        pLFP_nfreqs = pLFP_params['pLFP_nfreqs']
        delta_band = pLFP_params['delta_band']
        delta_pLFP_nfreqs = pLFP_params['delta_pLFP_nfreqs']
        # select channel id with highest average envelope power in delta_band
        select_ch_idx = 0
        max_mean_env = -np.inf
        for ch_idx in range(lfp.shape[1]):
            lfp_ch = lfp[:,ch_idx]
            _, pLFP, _, _ = compute_wavelet_transform(lfp_ch.values, fs, pLFP_band, n_freqs=pLFP_nfreqs, bandwidth=1.5, center=1.0)
            _, delta_pLFP, _, _ = compute_wavelet_transform(pLFP, fs, delta_band, n_freqs=delta_pLFP_nfreqs, bandwidth=1.5, center=1.0)

            if delta_pLFP.mean() > max_mean_env:
                max_mean_env = delta_pLFP.mean()
                select_ch_idx = ch_idx
        lfp = lfp[:,select_ch_idx]
        print("Selected max channel")
    else:
        print("******* WARNING, channel selection option not available - defaulting to middle channel ***********")
        lfp = lfp[:,np.round(lfp.shape[1] / 2).astype(np.int32)]
        return lfp,fs
    
    if timeinterval is not None:
        lfp = lfp.sel(time=slice(timeinterval[0],timeinterval[1]))

    if return_with_probe_id:
        return lfp, fs, probe_id, select_ch_idx, lfp.channel.values
    return lfp, fs

def get_middle_lfp(session,structure_acronym = "VISp",timeinterval=None,return_with_probe_id=False):
    # Pick a probe/area, e.g. VISp
    ch = session.channels
    ch_area = ch[ch.structure_acronym == structure_acronym]
    probe_id = ch_area.probe_id.mode()[0] # select probe with most channels within the structure, if ties select the first one
    #chan_ids = ch_area[(ch_area.probe_id == probe_id) & (ch_area.has_lfp)].index.values

    channel_ids = session.channels[(session.channels.probe_id == probe_id) & \
                          (session.channels.structure_acronym.isin([structure_acronym]))].index.values
    # xarray (time, channel), ~1250 Hz
    if timeinterval is not None:
        lfp = session.get_lfp(probe_id).sel(channel=slice(np.min(channel_ids), np.max(channel_ids)),
                                            time=slice(timeinterval[0],timeinterval[1]))
    else:
        lfp = session.get_lfp(probe_id).sel(channel=slice(np.min(channel_ids), 
                                                        np.max(channel_ids)))

    fs = session.probes.lfp_sampling_rate[probe_id]
    ch_idx = np.round(lfp.shape[1] / 2).astype(np.int32)
    lfp = lfp[:,ch_idx]
    print("Selected middle channel")

    if return_with_probe_id:
        return lfp, fs, probe_id, ch_idx, lfp.channel.values
    return lfp, fs