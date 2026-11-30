# %%
from pathlib import Path
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
import os
import numpy as np
# %%
data_root = "/Users/movitz/DATA/allen_ecephys_cache"
manifest_path = os.path.join(data_root, "manifest.json")

# %%
session_ids = np.asarray([(f.split('_'))[1] for f in os.listdir(data_root) if 'session' in f and not 'sessions.csv' in f]).astype(np.int64)
session_ids

# %%
cache = EcephysProjectCache.from_warehouse(manifest=Path(manifest_path))

sessions = cache.get_session_table()
session = cache.get_session_data(session_ids[2])   # use an ID you downloaded
print(session.units.head())
# %%
