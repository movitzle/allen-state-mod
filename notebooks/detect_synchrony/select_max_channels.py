# %%
from allen_ephys.session_utils import *
from allen_ephys.lfp_utils import *
from allen_ephys.signal_processing_utils import *
import pickle
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
# %%

class Session_data:

    def __init__(self,session_id):

        self.session = import_session(session_id,data_root=data_path,include_lfp=True)
        self.available_areas = get_available_areas(self.session,data_path)
        self.stim_epochs = self.session.get_stimulus_epochs()


    def get_stimulus_interval(self,stimname):
        ### Select time interval corresponding to the selected stimulus epoch
        if stimname == 'gratings':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "drifting_gratings_75_repeats"].iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'spontaneous':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "spontaneous"]
            g = g[g.duration == np.max(g.duration.values)]
            g = g.iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'natural':
            g = self.stim_epochs[self.stim_epochs.stimulus_name == "natural_movie_one_more_repeats"].iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)
        elif stimname == 'all':
            start_time = self.stim_epochs.start_time[0]
            stop_time = self.stim_epochs.stop_time.values[-1]
            g = pd.DataFrame([[start_time,stop_time]],columns=["start_time","stop_time"]).iloc[0]
            self.epoch_duration = (g.stop_time - g.start_time)

        self.start_time = g.start_time
        self.end_time = g.stop_time


    def load_activity_data(self,area):

        if area in self.available_areas:
            print(f"Loading data for {area}")

            _,_,self.probe_id, self.selected_ch_idx, self.lfp_channel_values = get_lfp(self.session,area,pLFP_params=pLFP_params,return_with_probe_id=True)
            
        else:
            print(f"Area {area} not available in this session. Available areas: {self.available_areas}")

# %%
data_path = "/Users/movitz/DATA/allen_ecephys_cache"
session_ids = get_session_ids(data_root=data_path)
pLFP_params = {'pLFP_band':[30,140], # Hz 
                   'pLFP_nfreqs':10,
                   'delta_band':[1,8], # Hz
                   'delta_pLFP_nfreqs':5
                }

channel_dict = {}
channel_dict["channels"] = {}
channel_dict["pLFP_params"] = pLFP_params

# %%
for session_id in session_ids:
    print(f"Processing session {session_id}")
    data = Session_data(session_id)
    channel_dict["channels"][session_id] = {}
    for region in data.available_areas:
        data.load_activity_data(region)
        channel_dict["channels"][session_id][region] = {'probe_id': data.probe_id, 'rel_channel_idx': data.selected_ch_idx, 'session_channel_idx': data.lfp_channel_values}

# %%
with open("selected_channels.pkl", "wb") as f:
    pickle.dump(channel_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
