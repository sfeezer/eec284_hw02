"""
EEC 284 Assignment 2 Problem 5
TFO Signal Analysis
Author: Shawn Feezer
Notes: resources used:
            https://stackoverflow.com/questions/12093594/how-to-implement-band-pass-butterworth-filter-with-scipy-signal-butter
            https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
            https://davrot.github.io/pytutorial/scipy/scipy.signal_butterworth/
            Gemini CLI - Gemini Pro 3 for syntax help and bugfixing
            Claude Sonnet 4.6 for eliminiating 0 prominance in FFT
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, spectrogram, find_peaks
import os

# ------------------ Local Functions ------------------

def estimate_carrier_frequencies(signal, Fs):
    # make input horizontal array
    sig = signal.flatten()
    n = len(sig)

    # get fft element magnitudes and freqs
    fft_vals = np.abs(np.fft.rfft(sig))
    fft_freqs = np.fft.rfftfreq(n, 1/Fs)

    # Suppress DC component to avoid it being selected as a peak 
    # this fix suggested by Claude Sonnet 4.6
    fft_vals[:100] = 0

    # isolate fft value peaks, discard very close neighbors, keep top two peaks.
    peaks, properties = find_peaks(fft_vals, distance=500, height=0)

    peak_heights = properties['peak_heights']
    top_two_height_idx = np.argsort(peak_heights)[-2:]
    best_peaks = peaks[top_two_height_idx]

    f1 = fft_freqs[best_peaks[1]]  # Largest
    f2 = fft_freqs[best_peaks[0]]  # Second largest

    return f1, f2

def iq_demodulate(signal, fc, Fs):
    sig = signal.flatten()
    # create time vector to hold sin data
    t = np.arange(len(sig)) / Fs

    # mult signal by ref to create s1
    sin1 = np.cos(2 * np.pi * fc * t)
    s1 = sig * sin1

    # mult signal by pi/2 phase shifted ref to create s2
    sin2 = np.sin(2 * np.pi * fc * t)
    s2 = sig * sin2

    # LPF s1 and s2 to create I and Q
    I = lowpass_filter(s1, 15, Fs)
    Q = lowpass_filter(s2, 15, Fs)

    # RMS of I and Q give alpha/2
    demod = np.sqrt(I**2 + Q**2)
    return demod

def lowpass_filter(data, cutoff, Fs):
    # original approach time series --FFT--> remove components > cutoff --IFFT--> was causing rininging in the results
    # butterworth filter is recommended
    # https://stackoverflow.com/questions/12093594/how-to-implement-band-pass-butterworth-filter-with-scipy-signal-butter
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
    # https://davrot.github.io/pytutorial/scipy/scipy.signal_butterworth/
    
    # set up params for butterworth, then execute
    nyquist = Fs / 2
    cut = cutoff/nyquist
    b, a = butter(4, cut, btype='low', analog=False)

    # filtfilt applies filter but does not time-shift results.
    return filtfilt(b,a,data)

def plot_spectrogram(signal, Fs, window_sec, overlap):
    # slam it through scipy.signal.spectrogram
    freq, time, Sxx = spectrogram(signal, fs=Fs, nperseg=(int)(window_sec * Fs), noverlap=(int)(window_sec * Fs * overlap), mode='psd')

    # plot it
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(freq, time, 10 * np.log10(Sxx.T), shading='gouraud')

    plt.xlabel('Frequency [Hz]')
    plt.ylabel('time [s]')
    plt.title('Spectrogram of signal lambda 2')

    plt.xlim([0, 5])

    plt.colorbar(label='Power/Frequency [dB/Hz]')
    plt.show()

# ------------------ File Path and Macros ------------------

filename = os.path.join('.', 'tfo_dataset', 'tfo_dataset.csv' ) 
Fs = 8000  # Sampling frequency in Hz
SSD = [1.5, 3, 4.5, 7, 10]  # Source-to-Detector Distances


# ------------------ Load Data ------------------

print("Reading: ", filename)
T = pd.read_csv(filename)
detector_data = T[['ch4Volts']].to_numpy().T
print("Read successful.")

# ------------------ Estimate Carrier Frequencies ------------------

f1, f2 = estimate_carrier_frequencies(detector_data, Fs)
print(f"Estimated carrier frequencies: f1 = {f1:.2f} Hz, f2 = {f2:.2f} Hz")

# ------------------ Demodulate with I/Q Method ------------------

WL1_D4_demod = iq_demodulate(detector_data, f1, Fs)
WL2_D4_demod = iq_demodulate(detector_data, f2, Fs)

# ------------------ Down-Sample by 100x ------------------

WL1_D4_down = WL1_D4_demod[::100]
WL2_D4_down = WL2_D4_demod[::100]

# ------------------ Plot Spectrogram ------------------

plot_spectrogram(WL2_D4_down, Fs / 100, 60, 0.5)

