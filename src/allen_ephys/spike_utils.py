import numpy as np

def get_raster(session, area_acronym, stimname):
    stim = session.stimulus_presentations    
    if stimname == 'gratings':
        g = stim[stim.stimulus_name == "drifting_gratings_75_repeats"]
        g = g[g.orientation != "null"]
        
    elif stimname == 'spontaneous':
        g = stim[stim.stimulus_name == "spontaneous"]
        g = g[g.duration == np.max(g.duration.values)]
        
    elif stimname == 'natural':
        g = stim[stim.stimulus_name == "natural_movie_one_more_repeats"]
        
    units = session.units[session.units.structure_acronym.str.match(area_acronym)]

    rasters = []
    for idx, presentationid in enumerate(g.index):
        df = session.presentationwise_spike_times(
            stimulus_presentation_ids=presentationid,
            unit_ids=units.index.values
        )

        times = df.index.values
        unitids_allen = df.unit_id.values
        unitids = [np.argwhere(units.index.values == id)[0][0] for id in unitids_allen]
        start_time = g.start_time.values[idx]

        raster = {"times": times - start_time, "unitid": unitids, "unitids_allen": unitids_allen}
        rasters.append(raster)

    return rasters
