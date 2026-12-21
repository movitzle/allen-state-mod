from allen_ephys.session_utils import *
import numpy as np
import copy
from allen_ephys.lfp_utils import get_lfp

class Session_data:

    def __init__(self,session_id,selected_channels,data_path):

        self.session_id = session_id
        self.session = import_session(session_id,data_root=data_path,include_lfp=True)
        self.available_areas = get_available_areas(self.session,data_path)
        self.stim_epochs = self.session.get_stimulus_epochs()
        self.channel_inds = selected_channels["channels"][self.session_id]


    def load_stimulus_presentation_data(self,area,stimname):
        self.stimname = stimname
        self.area = area
        if area in self.available_areas:
            self.stim_presentations = self.get_stimulus_presentations(stimname)
            print(f"Loading data for {self.area} during {self.stimname} stimulus epoch")
            self.LFPslcs, self.fs_LFP, self.rasters = self._load_activity_data(self.area,self.stim_presentations)
            self.r_mids, self.r_vels = self._load_running_data(self.stim_presentations)
        else:
            print(f"*** WARNING Area {area} not available in this session - NOTHING LOADED. Available areas: {self.available_areas} ***")


    def get_stimulus_presentations(self,stimname):
        ### Select time interval corresponding to the selected stimulus epoch

        if stimname == 'drifting_gratings':
            stim_presentations = self.stim_epochs[self.stim_epochs.stimulus_name.str.contains("drifting_gratings")]
        elif stimname == 'spontaneous':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            stim_presentations = g[g.duration == np.max(g.duration.values)]
        elif stimname == 'natural_movie':
            stim_presentations = self.stim_epochs[self.stim_epochs.stimulus_name.str.contains("natural_movie")]
        elif stimname == 'all':
            start_time = self.stim_epochs[self.stim_epochs.stimulus_name == 'flashes'].stop_time.values[0]
            stop_time = self.stim_epochs[self.stim_epochs.stimulus_name == 'dot_motion'].start_time.values[0]
            stim_presentations = pd.DataFrame([[start_time,stop_time,stop_time-start_time,"all"]],columns=["start_time","stop_time","duration","all"])
        else:
            print("*** WARNING - STIMNAME NOT AVAILABLE - DEFAULTS TO 'SPONTANEOUS'")
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            stim_presentations = g[g.duration == np.max(g.duration.values)]
        return stim_presentations


    def _get_raster(self,start_time,stop_time):
        units = self.session.units
        self.units = units[units["structure_acronym"] == self.area]
        self.unit_ids = np.unique(self.units.index.values)

        spike_times = copy.deepcopy(self.session.spike_times) # make deep copy to not overwrite time stamps
        raster = []
        for i in self.unit_ids:
            cond = (spike_times[i]>=start_time) & (spike_times[i]<stop_time)
            spkts = spike_times[i][cond]
            spkts -= start_time # align spike times to start of the stimulus epoch
            raster.append(spkts)

        return raster


    def _load_activity_data(self,area,stim_presentations):

        channel_idx = self.channel_inds[area]["rel_channel_idx"]
        LFP,fs_LFP = get_lfp(self.session,area,select_ch_idx=channel_idx)

        LFPslcs = []
        rasters = []
        for row in stim_presentations.itertuples():

            # Get spikes
            rasters.append(self._get_raster(row.start_time,row.stop_time))
            # Get LFPs
            LFPslc = LFP.sel(time=slice(row.start_time,row.stop_time)).copy(deep=True)
            LFPslc = LFPslc.assign_coords(time=LFPslc.time - row.start_time) # align lfp time stamps to start of epoch
            LFPslcs.append(LFPslc)

        return LFPslcs, fs_LFP, rasters


    def _load_running_data(self,stim_presentations):
        r_mids = []
        r_vels = []
        for row in stim_presentations.itertuples():
            # Get running activity
            r_mid = self.session.running_speed["start_time"] + \
            (self.session.running_speed["end_time"] - self.session.running_speed["start_time"]) / 2 - row.start_time # align to stimulus epoch
            r_vel = self.session.running_speed.velocity.values

            cond = (r_mid>=row.start_time)*(r_mid< row.stop_time)
            r_mids.append(r_mid[cond])
            r_vels.append(r_vel[cond])

        return r_mids, r_vels