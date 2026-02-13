import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.signal import find_peaks

# Set a professional style
plt.style.use('bmh')

def analyze_audio(file_path):
    print(f"Analyzing {file_path} (Standard Analysis)...")
    
    # Load the audio file
    y, sr = librosa.load(file_path, sr=None)
    
    # 1. WAVEFORM FIGURE
    fig1 = plt.figure(figsize=(14, 6))
    librosa.display.waveshow(y, sr=sr, color='#3498db', alpha=0.8)
    plt.title(f'1. Waveform - {os.path.basename(file_path)}', fontsize=16, fontweight='bold')
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Amplitude', fontsize=12)
    plt.tight_layout()
    plt.savefig("analysis_1_waveform.png")

    # 2. FFT FIGURE with Top 4 Peaks
    fig2 = plt.figure(figsize=(14, 8))
    X = np.fft.fft(y)
    X_mag = np.abs(X)
    f = np.linspace(0, sr, len(X_mag))
    
    half_index = len(X_mag) // 2
    f_pos = f[:half_index]
    mag_pos = X_mag[:half_index]
    
    # Peak Detection Logic
    # Ensure peaks are at least 50 Hz apart
    bin_spacing = f_pos[1] - f_pos[0]
    min_dist_bins = int(50 / bin_spacing)
    
    # We ignore very low frequencies (below 100Hz)
    start_idx = np.where(f_pos > 100)[0][0]
    peaks, props = find_peaks(mag_pos[start_idx:], distance=min_dist_bins, height=np.max(mag_pos)*0.01)
    peaks = peaks + start_idx

    # Sort by height and take top 4
    if len(peaks) > 0:
        peak_heights = props['peak_heights']
        top_indices = np.argsort(peak_heights)[-4:][::-1]
        top_peaks_f = f_pos[peaks[top_indices]]
        top_peaks_m = peak_heights[top_indices]
    else:
        top_peaks_f, top_peaks_m = [], []

    plt.plot(f_pos, mag_pos, color='#e74c3c', linewidth=1)
    plt.title('2. FFT (Frequency Domain) - Top 4 Peaks Identified', fontsize=16, fontweight='bold')
    plt.xlabel('Frequency (Hz)', fontsize=12)
    plt.ylabel('Magnitude', fontsize=12)
    plt.xlim(0, 8000)
    
    # Annotate Top 4 Peaks with staggering to prevent overlap
    colors = ['#c0392b', '#d35400', '#2980b9', '#16a085']
    max_m = np.max(mag_pos)
    for i, (pf, pm) in enumerate(zip(top_peaks_f, top_peaks_m)):
        x_offset = 200
        y_offset = (max_m * 0.05) if i % 2 == 0 else (max_m * 0.15)
        
        if i > 0 and abs(pf - top_peaks_f[i-1]) < 300:
             x_offset = 600 if i % 2 == 1 else 200

        plt.annotate(f'Peak {i+1}: {pf:.1f} Hz', 
                     xy=(pf, pm), 
                     xytext=(pf + x_offset, pm + y_offset),
                     arrowprops=dict(facecolor=colors[i%4], shrink=0.05, width=1, headwidth=5),
                     color=colors[i%4], fontsize=11, fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colors[i%4], alpha=0.8))

    plt.tight_layout()
    plt.savefig("analysis_2_fft.png")
    plt.savefig("analysis_2_fft.pdf")

    # 3. SPECTROGRAM FIGURE
    fig3 = plt.figure(figsize=(14, 8))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', cmap='magma')
    plt.title('3. Spectrogram (Time-Frequency Features)', fontsize=16, fontweight='bold')
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Frequency (Hz)', fontsize=12)
    plt.ylim(0, 8000)
    
    cbar = plt.colorbar(img, format='%+2.0f dB')
    cbar.set_label('Intensity (dB)', fontsize=12)

    plt.tight_layout()
    plt.savefig("analysis_3_spectrogram.png")

    print("\nAnalysis Files saved (Standard):")
    print("- analysis_1_waveform.png")
    print("- analysis_2_fft.png / .pdf")
    print("- analysis_3_spectrogram.png")
    
    print("\nOpening all 3 windows...")
    plt.show()

if __name__ == "__main__":
    audio_file = "quadcopter.mp3"
    if os.path.exists(audio_file):
        analyze_audio(audio_file)
    else:
        print(f"Error: {audio_file} not found!")
