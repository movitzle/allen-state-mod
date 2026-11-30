from hmmlearn import hmm
import h5py

def load_hmm(session_id):
    with h5py.File("hmm_model.h5", "r") as f:
        session_data = f[f"session_{session_id}"]

        hmm_data = session_data["hmm_model"]
        loaded_model = hmm.GaussianHMM(
            n_components=int(hmm_data.attrs["n_components"]),
            covariance_type=str(hmm_data.attrs["covariance_type"])
        )
        loaded_model.startprob_ = hmm_data["startprob_"][:]
        loaded_model.transmat_ = hmm_data["transmat_"][:]
        loaded_model.means_ = hmm_data["means_"][:]
        loaded_model.covars_ = hmm_data["covars_"][:]

    return loaded_model

def get_hmm_data(session_id):

    with h5py.File("hmm_model.h5", "r") as f:
        session_data = f[f"session_{session_id}"]

        inferred_states = session_data["inferred_states"][:]

        z_scored_power_per_band = session_data["z_scored_power_per_band"][:]

        state_idx = {"low_state": session_data.attrs["low_state"],"intermediate_state": session_data.attrs["intermediate_state"],"high_state": session_data.attrs["high_state"]}

    return inferred_states,z_scored_power_per_band,state_idx
