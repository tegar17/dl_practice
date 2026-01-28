import librosa, librosa.display
import matplotlib.pyplot as plt
import numpy as np

file = "soprano-sax.wav"

#waveform
signal, sr = librosa.load(file, sr=22050)
#librosa.display.waveshow(signal, sr=sr)
#plt.xlabel("time")
#plt.ylabel("amplitude")
#plt.show()

#fft
fft = np.fft.fft(signal)
magnitude = np.abs(fft)
frequency = np.linspace(0, sr, len(magnitude))

left_frequency = frequency[:int(len(frequency)/2)]
left_magnitude = magnitude[:int(len(frequency)/2)]

#plt.plot(left_frequency, left_magnitude)
#plt.xlabel("frequency")
#plt.ylabel("magnitude")
#plt.show()

#stft
n_fft = 2048
hop_length = 512
stft = librosa.stft(signal,n_fft= n_fft, hop_length=hop_length)
spectogram = np.abs(stft)
log_spectogram = librosa.amplitude_to_db(spectogram)
#librosa.display.specshow(log_spectogram, sr=sr, hop_length=hop_length)
#plt.xlabel("time")
#plt.ylabel("frequency")
#plt.colorbar()
#plt.show()

MFCC = librosa.feature.mfcc(y=signal, n_fft=n_fft, hop_length=hop_length, n_mfcc=13)
librosa.display.specshow(MFCC, sr=sr, hop_length=hop_length)
plt.xlabel("time")
plt.ylabel("MFCC")
plt.colorbar()
plt.show()
