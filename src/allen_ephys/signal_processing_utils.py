import numpy as np
import pywt
from scipy.signal import butter, sosfiltfilt, hilbert


def filter_bands(signal,fs,BANDS,order=4):
    #x = lfp.values
    #x_uV = x * 1e6 # convert LFP units from V to micro V
    if isinstance(BANDS,dict):
        filtered_signal = {}
        for key,band in BANDS.items():
            sos = butter(order, band, btype="bandpass", fs=fs, output="sos", analog=False)
            band_signal = sosfiltfilt(sos, signal)
            filtered_signal[key] = band_signal
    else: # Assume BANDS is now a tuple 
        sos = butter(order, BANDS, btype="bandpass", fs=fs, output="sos", analog=False)
        band_signal = sosfiltfilt(sos, signal)
        filtered_signal = band_signal

    return filtered_signal

def hilbert_transform(signal,include_phase=True):
    hilbert_x = hilbert(signal - signal.mean())
    env = np.abs(hilbert_x)
    if include_phase:
        phase = np.unwrap(np.angle(hilbert_x))
        return env, phase
    return env

def wavelet_transform(signal, fs, band=(2, 8), n_freqs=5, bandwidth=1.5, center=1.0, amplitude_normalization=True):
    """Complex Morlet CWT over `band`. Returns freqs, complex coefficients (n_freqs x n_t)."""
    
    wavelet = f'cmor{bandwidth}-{center}'          # cmor<B>-<C>
    freqs = np.linspace(band[0], band[1], n_freqs)
    # pywt wants scales: use scale = fc * fs / f to get the desired frequency f
    fc = pywt.central_frequency(wavelet)
    scales = fc * fs / freqs
    # Return freqs to check so we have correct frequencies
    coefs, freqs = pywt.cwt(signal - signal.mean(), scales, wavelet, sampling_period=1 / fs, method='fft')

    if amplitude_normalization:
        # Normalize amplitude to recover true amplitude of a sinusoid
        coefs *= 2 / np.sqrt(scales)[:, None]
    return freqs, coefs

def compute_wavelet_transform(signal, fs, band, n_freqs=5, bandwidth=1.5, center=1.0, zscore_signal=True, select_max_freq=True,amplitude_normalization=True):
    if zscore_signal:
        signal_std = np.std(signal)
        signal = (signal - signal.mean())/signal_std

    freqs, W = wavelet_transform(signal, fs, band, n_freqs, bandwidth, center, amplitude_normalization=amplitude_normalization)

    amp = np.abs(W)                                 # (n_freqs, n_t)

    if zscore_signal:
        amp *= signal_std                           # recover true units
        
    if select_max_freq:
        # collapse to one time series: amplitude at the best frequency per time point
        env = amp.max(axis=0)
        k = amp.argmax(axis=0)                          # index of dominant frequency
        inst_f = freqs[k]                               # dominant frequency over time
        phase = np.unwrap(np.angle(W[k, np.arange(W.shape[1])]))

        return freqs, env, inst_f, phase

    return freqs, amp

def detect_oscillation_episodes_wavelet(signal, fs, thr, band=(2, 8), min_cycles=3,
                                n_freqs=5, bandwidth=1.5, center=1.0,zscore_signal=True):

    freqs, env, inst_f, phase = compute_wavelet_transform(signal, fs, band, 
                                      n_freqs=n_freqs, bandwidth=bandwidth,
                                      center=center,zscore_signal=zscore_signal)
    above = env > thr

    edges = np.diff(above.astype(int))
    starts, ends = np.where(edges == 1)[0] + 1, np.where(edges == -1)[0] + 1
    if above[0]:  starts = np.r_[0, starts]
    if above[-1]: ends = np.r_[ends, len(above)]

    episodes = []
    for s, e in zip(starts, ends):
        # count cycles from the integrated dominant frequency (robust to phase jumps
        # when the argmax frequency switches)
        n_cycles = np.sum(inst_f[s:e]) / fs
        if n_cycles >= min_cycles:
            episodes.append(dict(start=s / fs, end=e / fs,
                                n_cycles=n_cycles))
            
    return episodes, {"freqs": freqs, "env": env, "inst_f": inst_f, 
            "phase": phase, "thr": thr, "band": band, "min_cycles": min_cycles}

def detect_oscillation_episodes_hilbert(signal, fs, thr, band=(2, 8), min_cycles=3):
    
    filtered_signal = filter_bands(signal-signal.mean(),fs,band,order=4)
    env, phase = hilbert_transform(filtered_signal)
    
    above = env > thr

    # contiguous segments above threshold
    edges = np.diff(above.astype(int))
    starts, ends = np.where(edges == 1)[0] + 1, np.where(edges == -1)[0] + 1
    if above[0]:  starts = np.r_[0, starts]
    if above[-1]: ends = np.r_[ends, len(above)]

    episodes = []
    for s, e in zip(starts, ends):
        n_cycles = (phase[e-1] - phase[s]) / (2 * np.pi)
        if n_cycles >= min_cycles:          # require repeated cycles
            episodes.append((s/fs, e/fs, n_cycles))
            episodes.append(dict(start=s / fs, end=e / fs,
                n_cycles=n_cycles))

    return {"env": env, "phase": phase, "episodes": episodes}