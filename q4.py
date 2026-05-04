# imports
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

# params
T = 10  # duration [s]
fs = 1000  # sampling rate [Hz]

# base time vector
t = np.arange(0, T, 1/fs)

# helper function for plotting since it's resued so much
def plotter(freq_graph):
    # plot the sum
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    # masking the function and plotting the remainder
    mask = t <= 0.05  
    plt.plot(t[mask] * 1000, freq_graph[mask]) 
    plt.title('Time Domain')
    plt.xlabel('Time [ms]')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # power spectrum via fft
    n = len(freq_graph)
    fft_vals = np.fft.fft(freq_graph)
    fft_freqs = np.fft.fftfreq(n, 1/fs)

    # mask away frequencies less than 0
    pos_mask = fft_freqs >= 0
    freqs = fft_freqs[pos_mask]

    # isolate the values we want and log scale it
    a_power = (np.abs(fft_vals[pos_mask])**2) / n
    a_power_db = 10 * np.log10(a_power) 

    # find values at specific frequencies
    idx_75 = np.argmin(np.abs(freqs - 75))
    idx_100 = np.argmin(np.abs(freqs - 100))
    val_75 = a_power_db[idx_75]
    val_100 = a_power_db[idx_100]

    # Find average power in the 0-200Hz range
    range_mask = (freqs >= 0) & (freqs <= 200)
    avg_power_200 = np.mean(a_power_db[range_mask])

    plt.subplot(2, 1, 2)
    plt.plot(freqs, a_power_db)
    plt.axhline(y=avg_power_200, color='green', linestyle='--', alpha=0.7, label=f'Avg Floor ({avg_power_200:.1f} dB)')
    plt.title('Power Spectrum')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Power (dB)')
    plt.xlim(0, 200)
    plt.grid(True)
    plt.legend()

    # Annotate the values
    plt.annotate(f'75Hz: {val_75:.1f} dB', xy=(75, val_75), xytext=(78, val_75 + 5),
                 arrowprops=dict(facecolor='red', arrowstyle='->'))
    plt.annotate(f'100Hz: {val_100:.1f} dB', xy=(100, val_100), xytext=(105, val_100 + 5),
                 arrowprops=dict(facecolor='blue', arrowstyle='->'))

    plt.tight_layout()
    plt.show()
# end plotter()


# *******
# part 4a
# *******

s1 = 1 * np.sin(2 * np.pi * 100 * t + 0)
s2 = 10 * np.sin(2 * np.pi * 75 * t + np.pi/2)

a_combined = s1 + s2

# plotter(a_combined)



# *******
# part 4b
# *******

noise_0p1 = np.random.normal(0, np.sqrt(0.1), len(t))
noise_0p7 = np.random.normal(0, np.sqrt(0.7), len(t))
noise_1p0 = np.random.normal(0, np.sqrt(1.0), len(t))
noise_2p0 = np.random.normal(0, np.sqrt(2.0), len(t))

noisy_base_0p1 = a_combined + noise_0p1
noisy_base_0p7 = a_combined + noise_0p7
noisy_base_1p0 = a_combined + noise_1p0
noisy_base_2p0 = a_combined + noise_2p0

# plotter(noisy_base_0p1)
# plotter(noisy_base_0p7)
# plotter(noisy_base_1p0)
# plotter(noisy_base_2p0)

# *******
# part 4c
# *******

p4c_noise_1 = np.random.normal(0, np.sqrt(1), len(t))
p4c_noise_2 = np.random.normal(0, np.sqrt(1), len(t))
p4c_noise_3 = np.random.normal(0, np.sqrt(1), len(t))

n = len(p4c_noise_1)
fft_vals_1 = np.fft.fft(p4c_noise_1)
fft_freqs_1 = np.fft.fftfreq(n, 1/fs)

fft_vals_2 = np.fft.fft(p4c_noise_2)

fft_vals_3 = np.fft.fft(p4c_noise_3)

# mask away frequencies less than 0
pos_mask_1 = fft_freqs_1 >= 0
freqs = fft_freqs_1[pos_mask_1]

# isolate the values we want and log scale it
power_1 = (np.abs(fft_vals_1[pos_mask_1])**2) / n
power_db_1 = 10 * np.log10(power_1) 

power_2 = (np.abs(fft_vals_2[pos_mask_1])**2) / n
power_db_2 = 10 * np.log10(power_2) 

power_3 = (np.abs(fft_vals_3[pos_mask_1])**2) / n
power_db_3 = 10 * np.log10(power_3) 


# find values at specific frequencies
idx_75 = np.argmin(np.abs(freqs - 75))
idx_100 = np.argmin(np.abs(freqs - 100))
val_75_1 = power_db_1[idx_75]
val_100_1 = power_db_1[idx_100]

val_75_2 = power_db_2[idx_75]
val_100_2 = power_db_2[idx_100]

val_75_3 = power_db_3[idx_75]
val_100_3 = power_db_3[idx_100]

# Find average power in the 0-200Hz range
range_mask = (freqs >= 0) & (freqs <= 200)
avg_power_200_1 = np.mean(power_db_1[range_mask])
avg_power_200_2 = np.mean(power_db_2[range_mask])
avg_power_200_3 = np.mean(power_db_3[range_mask])

# Plotting all on powers on same graph spectrum
plt.figure(figsize=(10, 6))
plt.plot(freqs, power_db_1, label='Noise 1', alpha=0.6)
plt.plot(freqs, power_db_2, label='Noise 2', alpha=0.6)
plt.plot(freqs, power_db_3, label='Noise 3', alpha=0.6)

plt.title('Power spectrum of three noise signals')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Power (dB)')
plt.xlim(0, 500)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# *******
# Part 4c: Comparison of Welch Parameters (using p4c_noise_1)
# *******

# Welch's method onto the noise
# Welch returns two things: frequencies and the PSD values
f_w1, p_w1 = sp_signal.welch(p4c_noise_1, fs = fs, window = 'hann', nperseg = 1024, noverlap = 512)
f_w2, p_w2 = sp_signal.welch(p4c_noise_2, fs = fs, window = 'hann', nperseg = 1024, noverlap = 512)
f_w3, p_w3 = sp_signal.welch(p4c_noise_3, fs = fs, window = 'hann', nperseg = 1024, noverlap = 512)

# Plotting the Welch results
plt.figure(figsize=(10, 6))
# We convert the PSD to dB: 10 * log10(Pxx)
plt.plot(f_w1, 10 * np.log10(p_w1), label='Welch Noise 1')
plt.plot(f_w2, 10 * np.log10(p_w2), label='Welch Noise 2')
plt.plot(f_w3, 10 * np.log10(p_w3), label='Welch Noise 3')

plt.title('Welch PSD Estimate of three noise signals')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Power (dB)')
plt.xlim(0, 500)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# Plot of parameter variants
fig, axes = plt.subplots(6, 1, figsize=(10, 18), sharex=True)

# calculate the variants using the same source (p4c_noise_1)
f2, p2 = sp_signal.welch(p4c_noise_1, fs=fs, window='hann', nperseg=2048, noverlap=1024)
f3, p3 = sp_signal.welch(p4c_noise_1, fs=fs, window='hann', nperseg=128, noverlap=64)
f4, p4 = sp_signal.welch(p4c_noise_1, fs=fs, window='hann', nperseg=1024, noverlap=256)
f5, p5 = sp_signal.welch(p4c_noise_1, fs=fs, window='hann', nperseg=1024, noverlap=768)

# Raw FFT
std0 = np.std(power_db_1)
axes[0].plot(freqs, power_db_1, color='gray', alpha=0.5)
axes[0].set_title(f'Baseline: Raw FFT (Std Dev: {std0:.2f} dB)')

# baseline Welch
db1_orig = 10 * np.log10(p_w1)
std1_orig = np.std(db1_orig)
axes[1].plot(f_w1, db1_orig, color='tab:orange')
axes[1].set_title(f'Welch (nperseg=1024, 50% overlap) - Std Dev: {std1_orig:.2f} dB')

# large window
db2 = 10 * np.log10(p2)
std2 = np.std(db2)
axes[2].plot(f2, db2, color='tab:blue')
axes[2].set_title(f'Welch: Large Window (nperseg=2048) - Std Dev: {std2:.2f} dB')

# sm window
db3 = 10 * np.log10(p3)
std3 = np.std(db3)
axes[3].plot(f3, db3, color='tab:green')
axes[3].set_title(f'Welch: Small Window (nperseg=128) - Std Dev: {std3:.2f} dB')

# small overlap
db4 = 10 * np.log10(p4)
std4 = np.std(db4)
axes[4].plot(f4, db4, color='tab:red')
axes[4].set_title(f'Welch: Low Overlap (25%) - Std Dev: {std4:.2f} dB')

# large overlap
db5 = 10 * np.log10(p5)
std5 = np.std(db5)
axes[5].plot(f5, db5, color='tab:purple')
axes[5].set_title(f'Welch: High Overlap (75%) - Std Dev: {std5:.2f} dB')

for ax in axes:
    ax.set_ylabel('Power (dB)')
    ax.set_xlim(0, 500)
    ax.grid(True)

axes[-1].set_xlabel('Frequency [Hz]')
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()
