# %%
import h5py
import numpy as np
import matplotlib.pyplot as plt
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session
import seaborn as sns
import pandas as pd
# %%
state_idx = []
with h5py.File("../processed_data/hmm_data.h5", "r") as f:
    session_ids = list(f.keys())
    session_ids = [int(str.split("_")[1]) for str in session_ids]

    for sid in session_ids:
        session_data = f[f"session_{sid}"]
        state_idx.append({"low_state": session_data.attrs["low_state"],"intermediate_state": session_data.attrs["intermediate_state"],"high_state": session_data.attrs["high_state"]})

# %% filter sessions where each all states have unique index
filtered_sessions = []
for sidx, sid in enumerate(session_ids):
    if np.all(np.unique(np.array(list(state_idx[sidx].values()))) == np.arange(3)):
        filtered_sessions.append(sid)
filtered_sessions

# %%
session_ids

data_dict = {"Pvalb": {"low": [], "high": []},"Sst": {"low": [], "high": []},"Vip": {"low": [], "high": []}}

# %%

cnt = 0

df = pd.DataFrame()
for sid in filtered_sessions:
    with h5py.File("../processed_data/opto_tag_data.h5", "a") as f:
        session_opto_data = f[f"session_{sid}"]

        cre_pos_units = session_opto_data["cre_pos_units"]

        rates = {"low_state": session_opto_data["firing_rates"]["low_state"][:],
        "intermediate_state": session_opto_data["firing_rates"]["intermediate_state"][:],
        "high_state": session_opto_data["firing_rates"]["high_state"][:]}

        Cre_type = session_opto_data.attrs["cre-type"]

        rel_rate_low =  (rates["low_state"] - rates["intermediate_state"]) / rates["intermediate_state"] * 100
        df_temp = pd.DataFrame({'abs_activity': rates['low_state'], 'rel_activity': rel_rate_low,'state': ['low']*len(cre_pos_units),'cre_type': [Cre_type]*len(cre_pos_units)},index=np.arange(len(cre_pos_units)) + cnt)
        cnt += len(cre_pos_units)
        df = pd.concat([df,df_temp])

        rel_rate_high =  (rates["high_state"] - rates["intermediate_state"]) / rates["intermediate_state"] * 100
        df_temp = pd.DataFrame({'abs_activity': rates['high_state'], 'rel_activity': rel_rate_high,'state': ['high']*len(cre_pos_units),'cre_type': [Cre_type]*len(cre_pos_units)},index=np.arange(len(cre_pos_units)) + cnt)
        cnt += len(cre_pos_units)
        df = pd.concat([df,df_temp])

# %%
sns.violinplot(data=df,hue='state',y='rel_activity',x='cre_type')

# %%
df[(df['cre_type']=='Sst')&(df['state']=='low')].rel_activity.values.mean(),df[(df['cre_type']=='Sst')&(df['state']=='high')].rel_activity.values.mean()

# %%
df[(df['cre_type']=='Pvalb')&(df['state']=='low')].rel_activity.values.mean(),df[(df['cre_type']=='Pvalb')&(df['state']=='high')].rel_activity.values.mean()

# %%
plt.hist(df[(df['cre_type']=='Sst')&(df['state']=='low')].rel_activity.values,bins='auto')

plt.hist(df[(df['cre_type']=='Sst')&(df['state']=='high')].rel_activity.values,alpha=0.5,bins='auto')
# %%
plt.hist(df[(df['cre_type']=='Pvalb')&(df['state']=='low')].rel_activity.values,bins='auto')

plt.hist(df[(df['cre_type']=='Pvalb')&(df['state']=='high')].rel_activity.values,alpha=0.5,bins='auto')

# %%
plt_cre_type = 'Sst'
plt.scatter(df[(df['cre_type']==plt_cre_type)&(df['state']=='low')].abs_activity.values,df[(df['cre_type']==plt_cre_type)&(df['state']=='low')].rel_activity.values)
plt.scatter(df[(df['cre_type']==plt_cre_type)&(df['state']=='high')].abs_activity.values,df[(df['cre_type']==plt_cre_type)&(df['state']=='high')].rel_activity.values)
# %%
plt_cre_type = 'Pvalb'
plt.scatter(df[(df['cre_type']==plt_cre_type)&(df['state']=='low')].abs_activity.values,df[(df['cre_type']==plt_cre_type)&(df['state']=='low')].rel_activity.values)
plt.scatter(df[(df['cre_type']==plt_cre_type)&(df['state']=='high')].abs_activity.values,df[(df['cre_type']==plt_cre_type)&(df['state']=='high')].rel_activity.values)

# %%
emission_means = []
with h5py.File("../processed_data/hmm_data.h5", "r") as f:
    session_ids = list(f.keys())
    session_ids = [int(str.split("_")[1]) for str in session_ids]

    for sid in session_ids:
        session_data = f[f"session_{sid}"]

        emission_means.append(session_data["hmm_model"]["means_"][:])
        zscore = session_data["z_scored_power_per_band"][:]
        #print(list(session_data.keys()))
# %%
sid = 1
nch = int(emission_means[sid].shape[1]/4)
emission_means[sid][:,:nch],emission_means[sid][:,2*nch:]
# %%
state_idx
# %%
zscore.shape
# %%
np.argsort((zscore[:,0,:]/zscore[:,-1,:]).mean(axis=1))
# %%
