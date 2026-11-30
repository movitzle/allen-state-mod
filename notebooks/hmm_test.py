# %%
import pandas as pd
import numpy as np
import os
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session, get_lfp, slice_lfp_by_structure, slice_lfp_by_time, get_available_probes
from allen_ephys.data_utils import get_spontaneous_time_stamps, get_running_speed, get_pupil_size, slice_and_scale_behavior, bin_behavior, bin_data, average_power
from hmmlearn import hmm
from scipy import signal
import matplotlib.pyplot as plt
# %%

data_path = "/Users/movitz/DATA2/allen_ecephys_cache"

sessions = get_sessions(data_root=data_path)
session_ids = get_session_ids(data_root=data_path)

sid = session_ids[0]
session = import_session(sid,data_root=data_path)

# %%
sessions[sessions.index==sid].head()

# %%


[np.char.split(str,'-') for str in np.unique(sessions.genotype.values)]


"Pvalb" in np.unique(sessions.genotype.values)[0]

"Sst" in np.unique(sessions.genotype.values)[0]

np.unique(sessions.genotype.values)

# %%
probe_lst = {probe_id : 
     list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
     for probe_id in get_available_probes(sid)}

probe_id = None
for key, values in probe_lst.items():
    if 'VISp' in values:
        probe_id = key

# %%
lfp = get_lfp(session,probe_id)

lfp_slice = slice_lfp_by_time(session,lfp)

lfp_visp = slice_lfp_by_structure(session,lfp_slice,probe_id)
lfp_visp = lfp_visp[:,:1]
# %%
fs = 1250
bands = [
        (3, 8),    # theta
        (10, 30),  # beta
        (30, 50),  # gamma1
        (50, 80),  # gamma2
    ]
sos_filters = [signal.butter(11,Wn=band,btype='bandpass',analog=False,output='sos',fs=fs) for band in bands]
# %%
filtered_signals = [signal.sosfiltfilt(sos, lfp_visp,axis=0) for sos in sos_filters]
# %%
hilbert_signals = [signal.hilbert(filtered_signal,axis=0) for filtered_signal in filtered_signals]

# %%
hilbert_signals = np.stack(hilbert_signals)
hilbert_signals.shape
# %%
instant_power = np.abs(hilbert_signals)**2

# %%
from einops import rearrange

#instant_power = rearrange(instant_power, 'b t c -> t (b c)')

instant_power = rearrange(instant_power, 'b t c -> t b c')

# %% Compute average power within 50 ms timebins
ms = 0.001
win = 50 * ms

tstart,tstop = get_spontaneous_time_stamps(session)
# %%
power_signals, power_time = average_power(instant_power,lfp_visp.time,fs,win,tstop-tstart,tstart)

# %%

z_score_power = (power_signals - power_signals.mean(axis=0,keepdims=True)) / power_signals.std(axis=0,keepdims=True)


# %%

input_signals = rearrange(z_score_power, 't b c -> t (b c)')

from sklearn.preprocessing import QuantileTransformer
qt = QuantileTransformer(output_distribution='normal',subsample=None)
no = qt.fit_transform(input_signals)

# %%
n_states = 3
hmm_model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100)

hmm_model.fit(no)

# %%
hmm_model.transmat_

# %%
hmm_model.startprob_

# %%

Z = hmm_model.predict(no)

# %%
np.unique(Z,return_counts=True)


# %%

#no_zscore = qt.fit_transform(z_score_power)

z_score_state_power_band = np.zeros((n_states,len(hilbert_signals),lfp_visp.shape[1]))

for band in range(len(hilbert_signals)):
    for state in range(n_states):
        state_power_band = z_score_power[Z == state,band,:]
        z_score_state_power_band[state,band,:] = state_power_band.mean(axis=0)


# %%
z_score_state_power_band.mean(axis=2)

# %%
hmm_model.score(no)

# %%

# %%
np.linalg.eig(np.cov(z_score_state_power_band.mean(axis=2)))

# %%
plt.hist(power_signals[:,0,0],bins='auto')

# %%
from sklearn.preprocessing import QuantileTransformer
qt = QuantileTransformer(output_distribution='normal',subsample=None)
#no = qt.fit_transform(z_score_power[:,0,0].reshape(-1, 1))
no = qt.fit_transform(input_signals)
plt.hist(no,bins='auto')

# %%
no.shape, input_signals.shape

# %%
from sklearn.preprocessing import PowerTransformer
pt = PowerTransformer()
plt.hist(z_score_power[:,0,0],bins='auto')
plt.figure()
plt.hist(pt.fit_transform(z_score_power[:,0,0].reshape(-1,1)),bins='auto')

# %%
no[:100,:2]

# %%
hmm_model.means_[0], hmm_model.means_[1], hmm_model.means_[2]

# %%
hmm_model.covars_[0], hmm_model.covars_[1], hmm_model.covars_[2]

# %%
plt.hist(z_score_power[:,0,0],bins='auto')
plt.xlim([-2,2])

# %%
plt.plot(power_time,no[:,0])
plt.plot(power_time,no[:,1])
plt.plot(power_time,no[:,2])
plt.plot(power_time,no[:,3])
plt.xlim([5000,5010])

# %%


ch = session.channels
ch = ch[ch["probe_id"] == probe_id]
ch["structure_acronym"].values

ch[(ch["probe_id"] == probe_id) & (ch["structure_acronym"] == 'VISp')]["probe_vertical_position"]

# %%
from scipy.ndimage import gaussian_filter
# 2. Retrieve CSD (returns an xarray.DataArray with dimensions: channel, time)
csd = session.get_current_source_density(probe_id)

# 3. Apply spatial smoothing along the channel axis (axis=0)
smoothed_csd = gaussian_filter(csd.values, sigma=(2, 1))  # (channel_sigma, time_sigma)

# Map channels to their vertical position and cortical structure
channels = session.channels.loc[csd.channel.values]
v1_mask = channels["structure_acronym"].str.contains("VISp", na=False)

# Filter CSD and positions to V1
v1_csd = smoothed_csd[v1_mask, :]
v1_depths = channels.loc[v1_mask, "probe_vertical_position"].values
times = csd.time.values

# Restrict to early onset window (30 ms to 60 ms)
time_mask = (times >= 0.03) & (times <= 0.06)
early_csd = v1_csd[:, time_mask]

# Find the channel index with the strongest sink (minimum value)
layer4_idx = np.unravel_index(np.argmin(early_csd), early_csd.shape)[0]
layer4_depth = v1_depths[layer4_idx]

print(f"Estimated Layer 4 center at vertical position: {layer4_depth} um")

# %%

data_root = "/Users/movitz/DATA2/allen_ecephys_cache"
df = pd.read_csv(data_root + '/sessions.csv')

# %%
session_ids
# %%
np.unique(df.set_index('id').loc[session_ids].specimen_id.values)