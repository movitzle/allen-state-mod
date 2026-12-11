import os
import subprocess
import numpy as np
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache


data_root = "/Users/movitz/DATA/allen_ecephys_cache"#"/home/user/DATA/movitz/allen_ecephys_cache"
os.makedirs(data_root,exist_ok=True)
manifest_path = os.path.join(data_root, "manifest.json")

# 1. Setup paths and S3 bucket URL
cache_dir = os.path.expanduser(data_root)
os.makedirs(cache_dir, exist_ok=True)
s3_base = "s3://allen-brain-observatory/visual-coding-neuropixels/ecephys-cache"

# 2. Download manifest and metadata tables via AWS CLI
for filename in ["manifest.json", "sessions.csv", "probes.csv", "channels.csv", "units.csv"]:
    local_file = os.path.join(cache_dir, filename)
    if not os.path.exists(local_file):
        subprocess.run(
            ["aws", "s3", "cp", "--no-sign-request", f"{s3_base}/{filename}", local_file],
            check=True
        )

# 3. Load sessions and probes metadata
cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

sessions = cache.get_session_table()
probes = cache.get_probes()
print(probes)

# Filter probes hitting VISp or Thalamus
#matching_probes = probes[(probes.ecephys_structure_acronyms.str.contains("VISp", regex=False) | probes.ecephys_structure_acronyms.str.contains("LGd", regex=False))
#                         & (probes.has_lfp_data)]

#matching_probes = probes[(probes.ecephys_structure_acronyms.str.contains("VIS", regex=False))& (probes.has_lfp_data)]
# Find all probes that contains a visual area
VIS_probes = [any(("VIS" in acronym) for acronym in arr) for arr in probes.ecephys_structure_acronyms.values]
# Find all probes that does not contain the high level classification 'VIS', this meant that the visual area could not be resolved
exact_area_probes = [all(("VIS" != acronym) for acronym in arr) for arr in probes.ecephys_structure_acronyms.values]
VIPx_probes = np.asarray(exact_area_probes)*np.asarray(VIS_probes)
matching_probes = probes[(VIPx_probes) & (probes.has_lfp_data)]
matching_probes_LGd = probes[(probes.ecephys_structure_acronyms.str.contains("LGd", regex=False))
                         & (probes.has_lfp_data)]

# 4. Filter sessions 
filtered_sessions = sessions[(sessions.session_type=='functional_connectivity')
                      &(sessions.full_genotype.str.contains('Cre', regex=False))
                      &(sessions.index.values >= 789848216)]

#filtered_sessions = sessions[sessions.index.values == 774875821]
# Keep only sessions that actually have at least one matching probe
valid_session_ids = [
    sid for sid in filtered_sessions.index
    if sid in matching_probes["ecephys_session_id"].values
]

print(f"Found {len(valid_session_ids)} sessions with Visual cort./Thalamus probes.")

# 5. Sync main NWB + ONLY matching probe LFP files per session
for session_id in valid_session_ids:
    session_probes = matching_probes[matching_probes["ecephys_session_id"] == session_id].index.tolist()
    session_probes.extend(matching_probes_LGd[matching_probes_LGd["ecephys_session_id"] == session_id].index.tolist())
    session_probes = np.unique(session_probes)

    s3_session_dir = f"{s3_base}/session_{session_id}/"
    local_session_dir = os.path.join(cache_dir, f"session_{session_id}")
    os.makedirs(local_session_dir, exist_ok=True)
    
    # Build AWS CLI command: exclude all LFP files first, then re-include only target probes
    cmd = [
        "aws", "s3", "sync", "--no-sign-request",
        "--exclude", "*_lfp.nwb"
    ]
    for probe_id in session_probes:
        cmd.extend(["--include", f"probe_{probe_id}_lfp.nwb"])
        
    cmd.extend([s3_session_dir, local_session_dir])
    
    print(f"Syncing session {session_id} | Target probes ({len(session_probes)}): {session_probes}")
    subprocess.run(cmd, check=True)

print("Targeted Visual Cortex & Thalamus sync complete!")