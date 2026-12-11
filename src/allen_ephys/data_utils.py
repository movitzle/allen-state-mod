import numpy as np
from copy import deepcopy
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler



############## Behavioral ###########################

def get_running_speed(session):
    running_speed_midpoints = session.running_speed["start_time"] + \
    (session.running_speed["end_time"] - session.running_speed["start_time"]) / 2

    rv = session.running_speed["velocity"].values

    df = session.running_speed.copy(deep=True)
    df["mid_time"] = running_speed_midpoints
    
    return df#{'velocity': rv, 'mid_time': running_speed_midpoints.values, 'start_time': session.running_speed["start_time"], 'end_time': }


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