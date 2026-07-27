# A Full Course in librosa

A hands-on, code-first course covering `librosa` from basic audio loading through building a real feature-extraction pipeline for machine learning. Written for someone comfortable with Python and NumPy but new to audio signal processing.

**Setup**

```bash
pip install librosa soundfile matplotlib numpy scipy
```

```python
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
```

---

## Module 1 — Loading and Understanding Audio

### 1.1 Loading a file

```python
# y: the audio time series (1D numpy array), sr: sampling rate (Hz)
y, sr = librosa.load("example.wav", sr=None)  # sr=None preserves native sample rate
print(y.shape, sr)
```

- `y` is a 1D (or 2D if `mono=False`) NumPy array of amplitude values between -1 and 1.
- `sr` (sample rate) is how many amplitude samples represent one second of audio. CD-quality is 44100 Hz; speech models often use 16000 Hz.
- By default `librosa.load` resamples to 22050 Hz and converts to mono. Pass `sr=None` to keep the original rate, and `mono=False` to keep stereo channels separate.

### 1.2 Duration and basic properties

```python
duration = librosa.get_duration(y=y, sr=sr)
n_samples = len(y)
print(f"{duration:.2f} seconds, {n_samples} samples at {sr} Hz")
```

### 1.3 Visualizing the waveform

```python
plt.figure(figsize=(12, 3))
librosa.display.waveshow(y, sr=sr)
plt.title("Waveform")
plt.xlabel("Time (s)")
plt.show()
```

### 1.4 Writing audio back out

```python
import soundfile as sf
sf.write("output.wav", y, sr)
```

**Exercise:** Load a short speech clip and a short music clip. Compare their waveforms — what visual differences do you notice in amplitude variation and periodicity?

---

## Module 2 — Time-Domain Features

These are computed directly from the waveform, without a frequency transform — cheap to compute and useful as quick signal descriptors.

### 2.1 Zero-crossing rate (ZCR)

How often the signal changes sign per frame — high for noisy/percussive sounds, low for smooth tonal sounds.

```python
zcr = librosa.feature.zero_crossing_rate(y)
print(zcr.shape)  # (1, n_frames)
plt.plot(zcr[0])
plt.title("Zero-Crossing Rate")
plt.show()
```

### 2.2 RMS energy

Root-mean-square energy per frame — a proxy for loudness over time.

```python
rms = librosa.feature.rms(y=y)
plt.plot(rms[0])
plt.title("RMS Energy")
plt.show()
```

**Key concept — framing:** librosa computes most features frame-by-frame rather than on the whole signal at once. Default `frame_length=2048` samples with `hop_length=512` (75% overlap). This windowing is the foundation for everything that follows.

---

## Module 3 — The Short-Time Fourier Transform (STFT) and Spectrograms

### 3.1 Why STFT

A single Fourier transform of the whole clip tells you *which frequencies are present*, but not *when*. The STFT slides a window across the signal and computes a Fourier transform on each window, giving you frequency content **over time** — the foundation of a spectrogram.

```python
D = librosa.stft(y, n_fft=2048, hop_length=512)
print(D.shape, D.dtype)  # (n_fft//2 + 1, n_frames), complex
```

`D` is complex: magnitude tells you *how much* of each frequency is present, phase tells you *where in its cycle* that frequency is. Most audio ML work uses only the magnitude.

### 3.2 Magnitude spectrogram in decibels

```python
S = np.abs(D)
S_db = librosa.amplitude_to_db(S, ref=np.max)

plt.figure(figsize=(12, 4))
librosa.display.specshow(S_db, sr=sr, hop_length=512, x_axis="time", y_axis="log")
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram (log frequency)")
plt.show()
```

- `y_axis="log"` shows frequency on a log scale, which matches human pitch perception better than linear Hz.
- Decibel (log-amplitude) scaling is standard because loudness perception is roughly logarithmic too.

### 3.3 STFT parameters that matter

| Parameter | Effect |
|---|---|
| `n_fft` | Larger = better frequency resolution, worse time resolution |
| `hop_length` | Smaller = more temporal detail, more frames, more compute |
| `win_length` | Window size for each FFT (defaults to `n_fft`) |

This is the fundamental **time-frequency tradeoff**: you cannot have arbitrarily good resolution in both time and frequency simultaneously (a consequence of the uncertainty principle applied to signals).

**Exercise:** Compute spectrograms of the same clip with `n_fft=512` and `n_fft=8192`. Compare sharpness in frequency vs. time.

---

## Module 4 — Mel Spectrograms

Human pitch perception is roughly logarithmic — we're much better at distinguishing 100 Hz from 200 Hz than 10,000 Hz from 10,100 Hz, even though both are 100 Hz apart. The **mel scale** warps frequency to match this.

```python
mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

plt.figure(figsize=(12, 4))
librosa.display.specshow(mel_spec_db, sr=sr, hop_length=512, x_axis="time", y_axis="mel")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")
plt.show()
```

- `n_mels` controls how many mel-frequency bins to use (128 is a common default; 40–80 is common for speech).
- Mel spectrograms are the standard input representation for most modern audio deep learning models (speech recognition, music tagging, audio classification) — they compress the frequency axis to what's perceptually relevant while staying a 2D "image-like" representation that convolutional networks handle well.

---

## Module 5 — MFCCs (Mel-Frequency Cepstral Coefficients)

MFCCs take the mel spectrogram one step further: apply a log, then a Discrete Cosine Transform (DCT) to decorrelate the mel bands into a compact set of coefficients.

```python
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
print(mfccs.shape)  # (13, n_frames)

plt.figure(figsize=(12, 4))
librosa.display.specshow(mfccs, sr=sr, x_axis="time")
plt.colorbar()
plt.title("MFCCs")
plt.show()
```

- Historically the dominant feature for speech recognition and speaker identification, before end-to-end deep learning made raw mel spectrograms more common.
- The first coefficient (MFCC 0) roughly captures overall energy; coefficients 1–13 capture spectral shape (formants, timbre).
- **Delta and delta-delta features** (rate of change) are often appended to capture temporal dynamics:

```python
mfcc_delta = librosa.feature.delta(mfccs)
mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
mfcc_full = np.vstack([mfccs, mfcc_delta, mfcc_delta2])  # shape (39, n_frames)
```

**When to use MFCCs vs. mel spectrograms:** MFCCs are compact and were historically used with classical ML (SVMs, GMMs, HMMs). Modern deep learning models generally work directly on mel spectrograms (or even raw waveforms) since they can learn better representations than the fixed DCT compression MFCCs apply.

---

## Module 6 — Spectral Shape Features

These summarize the "shape" of the spectrum in a single number per frame — useful as compact, interpretable features.

```python
spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)      # "brightness" — center of mass of the spectrum
spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)    # spread around the centroid
spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)        # frequency below which 85% of energy lies
spec_flatness = librosa.feature.spectral_flatness(y=y)             # tonal (low) vs. noisy (high)
spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)      # peak-valley contrast per frequency band
```

```python
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
for ax, feat, name in zip(
    axes, [spec_centroid, spec_bandwidth, spec_rolloff, spec_flatness],
    ["Centroid", "Bandwidth", "Rolloff", "Flatness"]
):
    ax.plot(feat[0])
    ax.set_title(name)
plt.tight_layout()
plt.show()
```

These are cheap, interpretable, and often used as auxiliary features alongside deep-learned representations, or in classical ML pipelines (e.g. random forests for audio classification) where interpretability matters.

---

## Module 7 — Chroma Features

Chroma features fold all octaves of a pitch class (e.g. all the "C"s, regardless of octave) into a single 12-dimensional vector representing the 12 pitch classes of Western music. Central to music information retrieval — chord recognition, key detection, cover song identification.

```python
chroma = librosa.feature.chroma_stft(y=y, sr=sr)
plt.figure(figsize=(12, 4))
librosa.display.specshow(chroma, sr=sr, x_axis="time", y_axis="chroma")
plt.colorbar()
plt.title("Chromagram")
plt.show()
```

There are several chroma variants: `chroma_stft` (from the raw spectrogram), `chroma_cqt` (from a constant-Q transform, better pitch resolution at low frequencies), and `chroma_cens` (energy-normalized, more robust to dynamics/timbre — better for matching tasks like cover-song detection).

---

## Module 8 — Onset Detection and Beat Tracking

### 8.1 Onset detection

Onsets are moments where a new sound event begins (a drum hit, a note attack).

```python
onset_env = librosa.onset.onset_strength(y=y, sr=sr)
onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
onset_times = librosa.frames_to_time(onset_frames, sr=sr)
print(onset_times)
```

### 8.2 Beat tracking and tempo

```python
tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
beat_times = librosa.frames_to_time(beat_frames, sr=sr)
print(f"Estimated tempo: {tempo:.1f} BPM")
```

```python
plt.figure(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr, alpha=0.5)
plt.vlines(beat_times, -1, 1, color="r", label="Beats")
plt.legend()
plt.show()
```

Beat tracking works by finding a periodicity in the onset strength envelope that's consistent with a plausible tempo, then aligning beat positions to strong onsets near the expected period.

---

## Module 9 — Harmonic-Percussive Source Separation (HPSS)

Splits a signal into harmonic (tonal, sustained — melody, chords) and percussive (transient, noisy — drums, attacks) components. Useful as a preprocessing step: beat tracking works better on the percussive component, chroma/pitch analysis works better on the harmonic component.

```python
y_harmonic, y_percussive = librosa.effects.hpss(y)

sf.write("harmonic.wav", y_harmonic, sr)
sf.write("percussive.wav", y_percussive, sr)
```

Internally, HPSS works by median-filtering the spectrogram horizontally (across time, which smooths out transients and keeps sustained harmonic content) and vertically (across frequency, which does the opposite), then using the two filtered versions as a soft mask.

---

## Module 10 — Pitch Tracking

### 10.1 pYIN (probabilistic YIN) — monophonic pitch estimation

```python
f0, voiced_flag, voiced_probs = librosa.pyin(
    y, sr=sr, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
)
times = librosa.times_like(f0, sr=sr)

plt.figure(figsize=(12, 4))
librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="log")
plt.plot(times, f0, color="cyan", linewidth=2, label="f0 (pYIN)")
plt.legend()
plt.show()
```

`f0` is the estimated fundamental frequency per frame (NaN where unvoiced). This is the standard modern approach for monophonic pitch tracking (single melodic line, e.g. a voice or solo instrument) — more robust than the older `piptrack` for that use case.

### 10.2 piptrack — spectrogram peak-based pitch tracking

```python
pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
```

Returns pitch candidates per frequency bin per frame, useful when you need multiple simultaneous pitch candidates rather than a single f0 estimate.

---

## Module 11 — Time Stretching, Pitch Shifting, and Effects

```python
y_stretched = librosa.effects.time_stretch(y, rate=1.5)   # 1.5x speed, same pitch
y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=4)  # up 4 semitones, same tempo
y_trimmed, index = librosa.effects.trim(y, top_db=20)      # remove leading/trailing silence
```

These are useful both for audio production tooling and as **data augmentation** for training audio ML models — pitch-shifting and time-stretching training clips is a standard way to make models more robust to natural variation.

---

## Module 12 — Building a Feature Extraction Pipeline for ML

Putting it together: a function that turns a raw audio file into a fixed-length feature vector suitable for a classical ML classifier (e.g. scikit-learn) or as a preprocessing step before a neural network.

```python
def extract_features(path, sr=22050, n_mfcc=13):
    y, sr = librosa.load(path, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=20)  # remove silence

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    # Aggregate each frame-level feature into (mean, std) across time —
    # collapses variable-length audio into a fixed-length vector.
    def summarize(feat):
        return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])

    feature_vector = np.concatenate([
        summarize(mfccs),
        summarize(chroma),
        summarize(spec_centroid),
        summarize(spec_bandwidth),
        summarize(spec_rolloff),
        summarize(zcr),
        summarize(rms),
    ])
    return feature_vector
```

```python
import glob
import pandas as pd

files = glob.glob("dataset/*.wav")
rows = [extract_features(f) for f in files]
df = pd.DataFrame(rows)
df["label"] = [f.split("/")[-1].split("_")[0] for f in files]  # adapt to your naming scheme
```

This `(mean, std)` aggregation trick is the simplest way to turn variable-length audio into fixed-length tabular features. For deep learning instead of classical ML, you'd typically skip aggregation and feed the full mel spectrogram (as a 2D "image") directly into a CNN, or the raw MFCC/mel sequence into an RNN/Transformer.

---

## Module 13 — Mini Project: A Simple Audio Classifier

End-to-end sketch combining everything above with scikit-learn.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

X = np.stack(df.drop(columns=["label"]).values)
y_labels = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y_labels, test_size=0.2, stratify=y_labels, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
```

For a deep-learning version, replace the feature extraction step with mel spectrograms kept as 2D arrays (no mean/std collapsing), and feed them into a small CNN:

```python
import torch
import torch.nn as nn

def audio_to_melspec_tensor(path, sr=22050, n_mels=128, fixed_frames=128):
    y, _ = librosa.load(path, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or truncate to a fixed number of time frames so batches can be stacked
    if mel_db.shape[1] < fixed_frames:
        pad = fixed_frames - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad)), mode="constant", constant_values=mel_db.min())
    else:
        mel_db = mel_db[:, :fixed_frames]

    return torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)  # (1, n_mels, fixed_frames)

class SimpleAudioCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.LazyLinear(n_classes)

    def forward(self, x):
        return self.classifier(self.net(x))
```

---

## Module 14 — Practical Notes and Common Pitfalls

- **Sample rate mismatches:** always check `sr` when combining features from files loaded with different sample rates — frequency-based features are meaningless if sample rates differ across your dataset.
- **Silence and leading/trailing gaps:** trim silence (`librosa.effects.trim`) before feature extraction, or padding artifacts will pollute your features.
- **`hop_length` consistency:** if you combine features from different `librosa.feature.*` calls (as in Module 12), keep `hop_length` consistent so frame counts align — otherwise `mean`/`std` aggregation hides the mismatch, but frame-level concatenation will break.
- **Power vs. amplitude vs. dB:** `librosa.power_to_db` expects power (squared amplitude, e.g. from `melspectrogram`); `librosa.amplitude_to_db` expects amplitude (e.g. from `np.abs(stft)`). Mixing these up silently gives wrong-scale results.
- **Mono vs. stereo:** most `librosa.feature.*` functions expect mono input by default; average or select a channel explicitly if working with stereo, or pass `mono=False` deliberately and handle both channels.
- **CPU cost:** STFT-based features are the main cost. If processing large datasets, batch-process with multiprocessing, or precompute and cache features to disk rather than recomputing per training epoch.

---

## Where to Go Next

- **`librosa.decompose`** — non-negative matrix factorization (NMF) for source separation beyond HPSS.
- **Constant-Q Transform (`librosa.cqt`)** — better frequency resolution at low frequencies than STFT, standard for music/pitch analysis.
- **`torchaudio`** — for GPU-accelerated, differentiable versions of many of these transforms when building end-to-end deep learning pipelines (librosa's transforms are CPU/NumPy-only).
- **Official docs and examples:** https://librosa.org/doc/latest/index.html — the "Advanced examples" gallery is a good next stop once you're comfortable with everything above.
