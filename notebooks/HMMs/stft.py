# %%
import pandas as pd
import numpy as np
import os
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes
from allen_ephys.data_utils import get_running_speed, get_pupil_size, slice_and_scale_behavior, bin_behavior

sessions = get_sessions()
print(sessions.head())

# %%
session_ids = get_session_ids()
session_ids
# %%
sid = session_ids[7]

session = import_session(sid)

# %% Return dict with available probe ids (keys) and the structures they contain (values)
probe_lst = {probe_id : 
     list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
     for probe_id in get_available_probes(sid)}
probe_lst

# %% Get probe id with VISp structure
probe_id = None
for key, values in probe_lst.items():
    if 'VISp' in values:
        probe_id = key
probe_id
# %%
lfp = get_lfp(session,probe_id)

lfp_slice = slice_lfp_by_time(session,lfp)

lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)

# %%
rv = get_running_speed(session)
pupil = get_pupil_size(session)

# %% Get behavioral variables within spontaneous activity period and normalize
rv_slc = slice_and_scale_behavior(rv,session,scale=False)
pupil_slc = slice_and_scale_behavior(pupil,session,scale=False)
# %%
rv_slc['values'].shape

# %%
rv_binned = bin_behavior(rv_slc,session,Fs=30,scale=True)
pupil_binned = bin_behavior(pupil_slc,session,Fs=30,scale=True)

# %%# STFT
from scipy import signal
from scipy.ndimage import gaussian_filter
import seaborn as sns
import matplotlib.pyplot as plt 
Fs_lfp = 1250 

def compute_psd(LFP):
    
    Sxs = []
    for channel in range(LFP.shape[1]):
        f, t, Sx = np.abs(np.array(signal.stft(LFP[:,channel], Fs_lfp, nperseg=2048), dtype=object))
        Sxs.append(Sx)
    Sxs = np.stack(Sxs)
    # Compute power in dB/Hz
    psd_db_hz = 10 * np.log10(Sxs)
    return f, t, psd_db_hz
# %%
f, t, Sxs = compute_psd(lfp_visp)

# %%
idx = np.argmin(np.abs(f - 100))
for ch in range(Sxs.shape[0]):
    x = Sxs[ch, :, :]
    x = np.array([(x_i - np.nanmean(x_i)) / np.std(x_i) for x_i in x])
    x = gaussian_filter(x, sigma=5)

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(5, 3), gridspec_kw={'height_ratios': [0.75, 0.25]})

    sns.heatmap(np.flipud(x[:idx, :]), cmap='Spectral_r', center=0, vmax=0.7, ax=ax[0],
                vmin=-0.7, xticklabels=100, cbar=False)


    ax[0].set_yticks(idx - np.arange(0, 170, 32), labels=np.round(f[np.arange(0, 170, 32)] / 10) * 10, rotation=0);
    ax[0].set_xticks([])
    ax[0].set_ylabel('Frequency (Hz)')
    ax[0].set_xlim([1300,1800])

    tstart = t[1300]#t[1700]
    tstop = t[1800]#t[2000]
    duration_rv = rv_binned['times'] - rv_binned['times'][0]
    within_cond = (duration_rv >= tstart) & (duration_rv < tstop)
    ax[1].plot(duration_rv[within_cond], rv_binned['values'][within_cond], color='k', lw=0.5)

    duration_pupil = pupil_binned['times'] - pupil_binned['times'][0]
    within_cond = (duration_pupil >= tstart) & (duration_pupil < tstop)
    ax[1].plot(duration_pupil[within_cond], pupil_binned['values'][within_cond] + 7, color='k', lw=0.5)
    ax[1].spines['top'].set_visible(False)
    ax[1].spines['right'].set_visible(False)
    ax[1].spines['bottom'].set_visible(False)
    ax[1].spines['left'].set_visible(False)
    ax[1].set_xlabel('Time (s)')
    #ax[1].set_ylim([-5,15])
    ax[1].set_yticks([])
    ax[1].set_xlim([tstart,tstop])
    plt.tight_layout()

# %%
print(hasattr(session, "get_current_source_density"))
