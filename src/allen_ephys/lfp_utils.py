import numpy as np
from allen_ephys.signal_processing_utils import filter_bands
def get_lfp(session,structure_acronym = "VISp",select_channel="middle",timeinterval=None,test_band=None,return_with_probe_id=False):
    # Pick a probe/area, e.g. VISp
    ch = session.channels
    ch_area = ch[ch.structure_acronym == structure_acronym]
    probe_id = ch_area.probe_id.mode()[0] # select probe with most channels within the structure, if ties select the first one
    #chan_ids = ch_area[ch_area.probe_id == probe_id].index.values

    channel_ids = session.channels[(session.channels.probe_id == probe_id) & \
                          (session.channels.structure_acronym.isin([structure_acronym]))].index.values
    # xarray (time, channel), ~1250 Hz
    lfp = session.get_lfp(probe_id).sel(channel=slice(np.min(channel_ids), 
                                                      np.max(channel_ids)))#(channel=np.intersect1d(chan_ids, channel_ids))
    fs = session.probes.lfp_sampling_rate[probe_id]

    if select_channel == "middle":
        lfp = lfp[:,np.round(lfp.shape[1] / 2).astype(np.int32)]
        print("Selected middle channel")
    elif select_channel == "median":
        lfp = lfp.median(axis=1)
        print("Selected median channel")
    elif select_channel == "max" and test_band is not None:
        from scipy.signal import hilbert
        # select channel id with highest average envelope power in test_band
        select_ch_idx = 0
        max_mean_env = -np.inf
        for ch_idx in range(lfp.shape[1]):
            lfp_ch = lfp[:,ch_idx]
            filtered_lfp = filter_bands(lfp_ch,fs,test_band,order=4)
            transformed_lfp = hilbert(filtered_lfp)
            envelope = np.abs(transformed_lfp)
            if envelope.mean() > max_mean_env:
                max_mean_env = envelope.mean()
                select_ch_idx = ch_idx
        lfp = lfp[:,select_ch_idx]
        print("Selected max channel")
    else:
        print("******* WARNING, channel selection option not available - defaulting to middle channel ***********")
        lfp = lfp[:,np.round(lfp.shape[1] / 2).astype(np.int32)]
        
    if timeinterval is not None:
        lfp = lfp.sel(time=slice(timeinterval[0],timeinterval[1]))

    if return_with_probe_id:
        return lfp, fs, probe_id
    return lfp, fs

