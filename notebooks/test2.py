# %%
import pandas as pd
import numpy as np
import os
from allen_ephys.data_utils import import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes, get_running_speed
data_root = "/Users/movitz/DATA/allen_ecephys_cache"
sessions = pd.read_csv(f"{data_root}/sessions.csv", index_col=0)
print(sessions.head())

# %%
session_ids = np.asarray([(f.split('_'))[1] for f in os.listdir(data_root) if 'session' in f and not 'sessions.csv' in f]).astype(np.int64)
session_ids

# %%
sid = session_ids[3]

session = import_session(sid)

# %% List available probes and the structures they contain
{probe_id : 
     list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
     for probe_id in get_available_probes(sid)}

# %%
probe_id = 868297129
lfp = get_lfp(session,probe_id)

lfp_slice = slice_lfp_by_time(session,lfp)

lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)


# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(10,2))
_ = plt.plot(lfp_slice.time, lfp_slice.sel(channel=lfp_slice.channel[10]))
_ = plt.plot(lfp_slice.time, lfp_slice.sel(channel=lfp_slice.channel[30]))

plt.xlabel('Time (s)')
plt.ylabel('LFP (V)')

# %%
plt.figure(figsize=(8,8))
im = plt.imshow(lfp_slice.T,aspect='auto',origin='lower',vmin=-1e-3,vmax=1e-3)
_ = plt.colorbar(im, fraction=0.036, pad=0.04)
_ = plt.xlabel('Sample number')
_ = plt.ylabel('Channel index')

# %% 
plt.figure(figsize=(8,4))
im = plt.imshow(lfp_visp.T,aspect='auto',origin='lower',vmin=-1e-3, vmax=1e-3)
_ = plt.colorbar(im, fraction=0.036, pad=0.04)
_ = plt.xlabel('Sample number')
_ = plt.ylabel('Channel index')

# %%
plt.figure(figsize=(10,2))
_ = plt.plot(lfp_visp.time, lfp_visp.sel(channel=lfp_visp.channel[10]))
_ = plt.plot(lfp_visp.time, lfp_visp.sel(channel=lfp_visp.channel[20]))

plt.xlabel('Time (s)')
plt.ylabel('LFP (V)')


# %%# STFT
from scipy import signal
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
from scipy.ndimage import gaussian_filter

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


    rv, rvt = get_running_speed(session)

    ax[1].plot(rvt, rv, color='k', lw=0.5)
    ax[1].spines['top'].set_visible(False)
    ax[1].spines['right'].set_visible(False)
    ax[1].spines['bottom'].set_visible(False)
    ax[1].spines['left'].set_visible(False)
    ax[1].set_xlabel('Time (s)')
    ax[1].set_xlim(rvt.values[0], rvt.values[-1])

    plt.tight_layout()
# %%
rvt.values[0], rvt.values[-1], lfp_visp.time.values[0], lfp_visp.time.values[-1]

# %%
lfp_visp