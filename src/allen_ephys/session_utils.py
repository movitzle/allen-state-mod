from pathlib import Path
import pandas as pd
import os
from allensdk.brain_observatory.ecephys.ecephys_session import EcephysSession
from allensdk.brain_observatory.ecephys.ecephys_session_api import EcephysNwbSessionApi
from pynwb import NWBHDF5IO
import numpy as np

data_root_default = "/home/user/DATA/movitz/allen_ecephys_cache"

def get_available_sessions(data_root=None):
    if data_root is None:
        data_root = data_root_default
    sessions = pd.read_csv(f"{data_root}/sessions.csv", index_col=0)
    return sessions


def get_session_ids(data_root=None,exclude_sessions_wo_LFP=True):
    if data_root is None:
        data_root = data_root_default
    session_ids = np.asarray([(f.split('_'))[1] for f in os.listdir(data_root) if 'session' in f and not 'sessions.csv' in f]).astype(np.int64)

    if exclude_sessions_wo_LFP:
        exclude_session_ids = [840012044] # exclude the session, it has missing LFP data
        for exclude_session_id in exclude_session_ids:
            session_ids = session_ids[session_ids != exclude_session_id]
    return session_ids


def import_session(session_id,data_root=None,include_lfp=True):
    if data_root is None:
        data_root = data_root_default
    session_dir = Path(data_root) / f"session_{session_id}"
    
    if include_lfp:
        lfp_files = {
            int(p.stem.split("_")[1]): p        # probe_868297129_lfp -> 868297129
            for p in session_dir.glob("probe_*_lfp.nwb")
        }    
    _open_ios = []  # keep references so the files stay open

    def make_opener(path):
        def opener():
            io = NWBHDF5IO(str(path), mode="r", load_namespaces=True)
            _open_ios.append(io)
            return io.read()
        return opener
    
    if include_lfp:
        api = EcephysNwbSessionApi(
            path=str(session_dir / f"session_{session_id}.nwb"),
            probe_lfp_paths={pid: make_opener(p) for pid, p in lfp_files.items()},
        )
    else:
        api = EcephysNwbSessionApi(
            path=str(session_dir / f"session_{session_id}.nwb"))
        
    session = EcephysSession(api=api)

    for io in _open_ios:
        io.close()

    return session

def get_available_probes(session_id,data_root=None):
    if data_root is None:
        data_root = data_root_default
    session_dir = Path(data_root) / f"session_{session_id}"

    lfp_files = [
        int(p.stem.split("_")[1])
        for p in session_dir.glob("probe_*_lfp.nwb")
    ]
    return lfp_files

def get_available_areas(session,data_root=None):
    if data_root is None:
        data_root = data_root_default
    probe_lst = {probe_id : 
        list(session.channels[session.channels.probe_id == probe_id].structure_acronym.unique())
        for probe_id in get_available_probes(session.ecephys_session_id,data_root=data_root)}
    available_areas = []
    for key,probe_areas in probe_lst.items():        
        available_areas.extend([area for area in probe_areas if area is not None and "VIS" in area])
    return np.unique(available_areas)