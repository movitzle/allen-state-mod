import os
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache


data_root = "/Users/movitz/DATA/allen-brain-observatory/visual-coding-neuropixels/ecephys-cache/"

os.makedirs(data_root,exist_ok=True)
manifest_path = os.path.join(data_root, "manifest.json")


secPerHour = 3600

cache = EcephysProjectCache.from_warehouse(manifest=manifest_path,timeout=3*secPerHour)

sessions = cache.get_session_table()

# 1. Find all session from the functional_connnectivity dataset 
# (contains longer spontaneous activity periods)
# 2. Extract all sessions with Cre-mice
# 3. Extract all sessions which has mapped primary visual cortex
# 4. Extract all sessions where the optotagging is done by laser, i.e., index.values >= 789848216
#  (increased reliability in evoked responses)
desired_sessions = sessions[(sessions.session_type=='functional_connectivity')
                      &(sessions.full_genotype.str.contains('Cre', regex=False))
                      &(sessions.ecephys_structure_acronyms.str.contains('VISp', regex=False))
                      &(sessions.index.values >= 789848216)]

# Take first session
session_id = desired_sessions.index[1]
# Download
session = cache.get_session_data(session_id)
# 'links': {}}, "Could not construct NWBFile object due to: Can't instantiate abstract class NWBFile with abstract method external_resources")