from pathlib import Path
import pandas as pd
import os
from allensdk.brain_observatory.ecephys.ecephys_session import EcephysSession
from allensdk.brain_observatory.ecephys.ecephys_session_api import EcephysNwbSessionApi
from pynwb import NWBHDF5IO
import numpy as np
from copy import deepcopy
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.integrate import simpson

data_root_default = "/home/user/DATA/movitz/allen_ecephys_cache"

def get_sessions(data_root=None):
    if data_root is None:
        data_root = data_root_default
    sessions = pd.read_csv(f"{data_root}/sessions.csv", index_col=0)
    return sessions


def get_session_ids(data_root=None):
    if data_root is None:
        data_root = data_root_default
    return np.asarray([(f.split('_'))[1] for f in os.listdir(data_root) if 'session' in f and not 'sessions.csv' in f]).astype(np.int64)


def get_available_probes(session_id,data_root=None):
    if data_root is None:
        data_root = data_root_default
    session_dir = Path(data_root) / f"session_{session_id}"

    lfp_files = [
        int(p.stem.split("_")[1])
        for p in session_dir.glob("probe_*_lfp.nwb")
    ]
    return lfp_files


def import_session(session_id,data_root=None):
    if data_root is None:
        data_root = data_root_default
    session_dir = Path(data_root) / f"session_{session_id}"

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

    api = EcephysNwbSessionApi(
        path=str(session_dir / f"session_{session_id}.nwb"),
        probe_lfp_paths={pid: make_opener(p) for pid, p in lfp_files.items()},
    )
    session = EcephysSession(api=api)

    for io in _open_ios:
        io.close()

    return session


def get_spontaneous_time_stamps(session):
    #Find the time stamp of the longest spontaneous activity trial (about 30 mins). Remove first 1 sec. 

    presentation_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'spontaneous']
    presentation_table = presentation_table[presentation_table.duration == np.max(presentation_table.duration)]

    t_start = presentation_table.start_time.values[0]
    t_stop = presentation_table.stop_time.values[0]

    return t_start,t_stop


def get_lfp(session,probe_id):
    lfp = session.get_lfp(probe_id)
    return lfp


def slice_lfp_by_time(session,lfp):
    t_start,t_stop = get_spontaneous_time_stamps(session)

    lfp_slice = lfp.sel(time=slice(t_start-2,t_stop+2))

    return lfp_slice


def slice_lfp_by_structure(session,lfp,probe_id):
    channels = session.channels   # indexed by channel id
    visp_ids = channels[
        (channels["probe_id"] == probe_id)
        & (channels["structure_acronym"] == "VISp")
    ].index.values

    # keep only IDs that are actually in this LFP array
    visp_ids = np.intersect1d(visp_ids, lfp.channel.values)

    lfp_visp = lfp.sel(channel=visp_ids)
    return lfp_visp


############## Behavioral ###########################

def get_running_speed(session):
    running_speed_midpoints = session.running_speed["start_time"] + \
    (session.running_speed["end_time"] - session.running_speed["start_time"]) / 2

    rv = session.running_speed["velocity"].values

    return {'values': rv, 'times': running_speed_midpoints.values, 'start_times': running_speed_midpoints.values}


def get_pupil_size(session):
    gaze_data = session.get_screen_gaze_data()
    time = gaze_data.index.values
    pupil_size = gaze_data.raw_pupil_area.values
    min_val = np.min(pupil_size[~np.isnan(pupil_size)])
    imputer = SimpleImputer(missing_values=np.nan,strategy='constant',fill_value=min_val)
    scaled_data = imputer.fit_transform(pupil_size.reshape(-1,1))
    return {'values': scaled_data, 'times': time}


def slice_and_scale_behavior(data,session,scale=True):
    data = deepcopy(data)

    tstart, tstop = get_spontaneous_time_stamps(session)
    data['values'] = data['values'][data['times'] >= tstart]
    data['times'] = data['times'][data['times'] >= tstart]

    data['values'] = data['values'][data['times'] < tstop]
    data['times'] = data['times'][data['times'] < tstop]

    if scale:
        scaler = StandardScaler()
        data['values'] = scaler.fit_transform(data['values'].reshape(-1,1))
    return data


def bin_behavior(data,session,Fs=30,scale=True):

    data = deepcopy(data)
    t_start,t_stop = get_spontaneous_time_stamps(session)
    
    t0 = t_start
    duration = t_stop - t_start
    binned_values, time_bins = bin_data(data['values'],data['times'],Fs,duration,t0)
    binned_data = {'values': binned_values, 'times': time_bins}

    if scale:
        scaler = StandardScaler()
        binned_data['values'] = scaler.fit_transform(binned_data['values'].reshape(-1,1))

    return binned_data


def bin_data(values,time,Fs,duration,t0):
    ndims_org = values.ndim

    if ndims_org==1:
        values = np.expand_dims(values,axis=-1)

    win = 1/Fs
    T_n = int(duration * Fs)
    binned_values = np.zeros((T_n,values.shape[1]))
    for tidx in range(T_n):
        if tidx % 1000 == 0:
            print(tidx)
        mask = np.where((time >= t0 + tidx * win) & (time < t0 + (tidx + 1) * win))
        if len(mask[0]) > 0:
            binned_values[tidx,:] = np.nanmean(values[mask[0],:],axis=0)
        else:
            binned_values[tidx,:] = binned_values[tidx-1,:]

    #[np.nanmean(values[np.where((time >= t0 + tidx * win) & (time <= t0 + (tidx + 1) * win))[0],:],axis=0) for tidx in range(T_n) if len(np.where((time >= t0 + tidx * win) & (time <= t0 + (tidx + 1) * win))[0])>0 else np.nanmean(values[np.where((time >= t0 + (tidx - 1) * win) & (time <= t0 + (tidx) * win))[0],:],axis=0)]

    binned_time = np.arange(binned_values.shape[0])/Fs + t0

    if ndims_org==1:
        binned_values = np.squeeze(binned_values)

    return np.asarray(binned_values), binned_time


def average_power(instant_power,time,Fs,win,duration,t0):

    T_n = int(duration * 1 / win)
    power = np.zeros((T_n,instant_power.shape[1],instant_power.shape[2]))
    for tidx in range(T_n):
        if tidx % 1000 == 0:
            print(tidx)
        mask = np.where((time >= t0 + tidx * win) & (time < t0 + (tidx + 1) * win))
        if len(mask[0]) > 0:
            power[tidx,:,:] = 1/win*simpson(instant_power[mask[0],:,:],dx=1/Fs,axis=0)
        else:
            power[tidx,:,:] = power[tidx-1,:,:]

    power_time = np.arange(power.shape[0])*win + t0

    return np.asarray(power), power_time