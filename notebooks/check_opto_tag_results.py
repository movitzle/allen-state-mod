# %%
import h5py
import numpy
import matplotlib.pyplot as plt
from allen_ephys.data_utils import get_session_ids, get_sessions, import_session
import seaborn as sns
# %%
session_ids = get_session_ids()

with h5py.File("./processed_data/hmm_data.h5", "r") as f:
    session_ids = list(f.keys())
    session_ids = [int(str.split("_")[1]) for str in session_ids]

# %%
session_ids
# %%
sid = session_ids[7]

data_dict = {"Pvalb": {"low": [], "high": []},"Sst": {"low": [], "high": []},"Vip": {"low": [], "high": []}}

# %%
for sid in session_ids:
    with h5py.File("./processed_data/opto_tag_data.h5", "a") as f:
        session_opto_data = f[f"session_{sid}"]

        cre_pos_units = session_opto_data["cre_pos_units"]

        rates = {"low_state": session_opto_data["firing_rates"]["low_state"][:],
        "intermediate_state": session_opto_data["firing_rates"]["intermediate_state"][:],
        "high_state": session_opto_data["firing_rates"]["high_state"][:]}

        Cre_type = session_opto_data.attrs["cre-type"]

        data_dict[Cre_type]["low"].append((rates["low_state"] - rates["intermediate_state"]) / rates["intermediate_state"] * 100)
        data_dict[Cre_type]["high"].append((rates["low_state"] - rates["intermediate_state"]) / rates["intermediate_state"] * 100)
# %%

plt_data = []
plt_data.append()
plt_data.append((rates["high_state"] - rates["intermediate_state"]) / rates["intermediate_state"] * 100)

# %%

# %%
sns.violinplot(data = plt_data)
# %%
