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

## Module 15 — Deep Dive: The Mathematics of STFT Windowing

### 15.1 Why you can't just chop the signal into blocks

The naive way to get "frequency content over time" is to slice the signal into non-overlapping blocks and take a DFT of each. This is equivalent to multiplying the signal by a **rectangular window**:

$$x_w[n] = x[n] \cdot w[n], \quad w[n] = \begin{cases} 1 & 0 \le n < N \\ 0 & \text{otherwise} \end{cases}$$

Multiplication in the time domain corresponds to **convolution in the frequency domain**:

$$X_w(f) = X(f) * W(f)$$

where $W(f)$ is the Fourier transform of the window itself. This is the key fact that explains everything about windowing: whatever the window's own spectrum looks like, it smears into every frequency estimate you compute.

### 15.2 The rectangular window's spectrum is the problem

The Fourier transform of a rectangular window of length $N$ is a **sinc function** (Dirichlet kernel):

$$W(f) = \frac{\sin(\pi f N)}{\sin(\pi f)}$$

A sinc has a narrow main lobe but slowly-decaying side lobes — falling off at only about **13 dB below the peak** for the first side lobe, decaying at roughly $1/f$ (about -6 dB/octave). In practice this means: a strong pure tone at one frequency "leaks" energy into distant frequency bins where nothing is actually happening — a phenomenon called **spectral leakage**. This is why a raw rectangular-window spectrogram of a clean sine wave still shows visible energy far from the true frequency.

### 15.3 Tapered windows trade leakage for resolution

Tapered windows (Hann, Hamming, Blackman) smoothly reduce the signal's amplitude to (near) zero at the block edges instead of cutting it off abruptly. This removes the sharp discontinuity that causes bad side-lobe behavior, at the cost of a **wider main lobe** (worse ability to distinguish two close frequencies).

| Window | Main lobe width (bins) | First side lobe (dB) | Side lobe roll-off |
|---|---|---|---|
| Rectangular | 2 | -13 dB | -6 dB/octave |
| Hann | 4 | -31 dB | -18 dB/octave |
| Hamming | 4 | -43 dB | -6 dB/octave |
| Blackman | 6 | -58 dB | -18 dB/octave |

librosa's `stft` uses a **Hann window** by default — a reasonable general-purpose compromise: much better leakage suppression than rectangular, without the wider main lobe of Blackman.

```python
# Explicit control over the window
D_hann = librosa.stft(y, n_fft=2048, window="hann")
D_hamming = librosa.stft(y, n_fft=2048, window="hamming")
D_rect = librosa.stft(y, n_fft=2048, window="boxcar")  # rectangular, for comparison
```

The Hann window itself is defined as:

$$w[n] = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)$$

— a raised cosine that is exactly 0 at both edges and 1 at the center, which is what gives it clean side-lobe behavior.

### 15.4 The time-frequency uncertainty principle, precisely

This isn't just an engineering rule of thumb — it's a real mathematical constraint. For any window (or any signal), the product of its time-duration spread $\sigma_t$ and frequency-bandwidth spread $\sigma_f$ obeys:

$$\sigma_t \cdot \sigma_f \ge \frac{1}{4\pi}$$

with equality achieved uniquely by a **Gaussian window**. This is the audio-signal-processing analogue of the Heisenberg uncertainty principle (same mathematics, applied to time and frequency instead of position and momentum). Concretely:

- Increase `n_fft` → narrower frequency bins (better frequency resolution) → but each STFT frame spans more time → worse time resolution (you can no longer tell exactly *when* within that window an event happened).
- Decrease `n_fft` → better time resolution, worse frequency resolution.

There is no window or parameter choice that escapes this trade-off — only where you sit on the curve.

### 15.5 The COLA constraint (why `hop_length` isn't arbitrary)

If you want to reconstruct the original signal from its STFT (inverse STFT, used e.g. in `librosa.istft` or in vocoders that synthesize audio from a spectrogram), overlapping windowed segments must sum back to a constant when added together — the **Constant Overlap-Add (COLA)** condition:

$$\sum_{m} w[n - mH] = \text{constant} \quad \forall n$$

where $H$ is the hop length. For a Hann window, COLA is satisfied exactly at 50% or 75% overlap (i.e. `hop_length = n_fft // 2` or `n_fft // 4`), which is why `hop_length = n_fft // 4` is librosa's default — it isn't an arbitrary convenience number, it's chosen so overlap-add reconstruction is numerically exact.

### 15.6 Zero-padding is not extra resolution

A common misconception: padding each frame with zeros before the FFT (e.g. `n_fft=2048` but zero-padded to 4096) gives you a spectrum with more frequency bins — but this **interpolates** the existing spectral estimate rather than genuinely resolving closer frequencies. True frequency resolution is set by the *actual* window length (how much real signal you analyzed), not the FFT size. Zero-padding makes plots look smoother; it does not let you distinguish two frequencies that were truly unresolvable given your window length.

---

## Module 16 — A Proper PyTorch `Dataset` and `DataLoader` for Mel-Spectrogram CNNs

This builds a production-shaped audio classification pipeline: file-based `Dataset`, fixed-length batching, on-the-line spectrogram computation, optional caching, SpecAugment-style augmentation, and a working `DataLoader` + training loop.

### 16.1 Directory / manifest assumptions

```python
# Expects a CSV manifest with columns: filepath,label
# e.g.
# dataset/cat_001.wav,cat
# dataset/dog_014.wav,dog
import pandas as pd
manifest = pd.read_csv("manifest.csv")
```

### 16.2 The `Dataset` class

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import librosa

class MelSpectrogramDataset(Dataset):
    def __init__(
        self,
        manifest_df,
        sr=22050,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        fixed_frames=128,
        label_to_idx=None,
        augment=False,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.fixed_frames = fixed_frames
        self.augment = augment

        # Build a stable label -> integer mapping (or reuse one, e.g. from train set)
        if label_to_idx is None:
            labels = sorted(self.df["label"].unique())
            self.label_to_idx = {lab: i for i, lab in enumerate(labels)}
        else:
            self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.df)

    def _load_melspec(self, path):
        y, _ = librosa.load(path, sr=self.sr)
        y, _ = librosa.effects.trim(y, top_db=20)

        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft,
            hop_length=self.hop_length, n_mels=self.n_mels,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Fix time dimension: pad with the spectrogram's own floor value, or truncate
        n_frames = mel_db.shape[1]
        if n_frames < self.fixed_frames:
            pad_width = self.fixed_frames - n_frames
            mel_db = np.pad(
                mel_db, ((0, 0), (0, pad_width)),
                mode="constant", constant_values=mel_db.min(),
            )
        else:
            start = np.random.randint(0, n_frames - self.fixed_frames + 1) if self.augment else 0
            mel_db = mel_db[:, start:start + self.fixed_frames]

        return mel_db

    def _spec_augment(self, mel_db, freq_mask_width=12, time_mask_width=16):
        """SpecAugment-style masking: zero out random frequency and time bands.
        A simple, effective regularizer for audio CNNs — cheap and works well
        even without other augmentation."""
        mel_db = mel_db.copy()
        n_mels, n_frames = mel_db.shape

        f0 = np.random.randint(0, max(1, n_mels - freq_mask_width))
        mel_db[f0:f0 + freq_mask_width, :] = mel_db.min()

        t0 = np.random.randint(0, max(1, n_frames - time_mask_width))
        mel_db[:, t0:t0 + time_mask_width] = mel_db.min()

        return mel_db

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mel_db = self._load_melspec(row["filepath"])

        if self.augment:
            mel_db = self._spec_augment(mel_db)

        # Per-sample normalization (zero mean, unit variance) — stabilizes training
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)

        x = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)  # (1, n_mels, fixed_frames)
        y_idx = self.label_to_idx[row["label"]]
        return x, y_idx
```

### 16.3 Splitting and building loaders

```python
from sklearn.model_selection import train_test_split

train_df, val_df = train_test_split(
    manifest, test_size=0.2, stratify=manifest["label"], random_state=42
)

train_ds = MelSpectrogramDataset(train_df, augment=True)
# Reuse the exact label mapping from the training set — critical, otherwise
# label indices could differ between splits.
val_ds = MelSpectrogramDataset(val_df, augment=False, label_to_idx=train_ds.label_to_idx)

train_loader = DataLoader(
    train_ds, batch_size=32, shuffle=True,
    num_workers=4, pin_memory=True, drop_last=True,
)
val_loader = DataLoader(
    val_ds, batch_size=32, shuffle=False,
    num_workers=2, pin_memory=True,
)
```

- `num_workers > 0` runs `__getitem__` (including librosa loading/feature extraction) in parallel subprocesses — important since librosa spectrogram computation is CPU-bound and would otherwise bottleneck GPU training.
- `pin_memory=True` speeds up the CPU→GPU transfer when training on CUDA.
- `drop_last=True` on the training loader avoids a small, unstable final batch (matters for BatchNorm).

### 16.4 Caching features to disk (when I/O becomes the bottleneck)

If your dataset is large and re-computing mel spectrograms every epoch dominates training time, precompute once:

```python
import os

def precompute_and_cache(df, cache_dir="cache", **kwargs):
    os.makedirs(cache_dir, exist_ok=True)
    ds = MelSpectrogramDataset(df, augment=False, **kwargs)
    for i in range(len(ds)):
        x, y_idx = ds[i]
        np.save(os.path.join(cache_dir, f"{i}.npy"), x.numpy())
```

Then build a lightweight `Dataset` that just loads `.npy` files — trades disk space for CPU time, and lets you apply augmentation *after* loading the cached (unaugmented) spectrogram if you still want on-the-fly SpecAugment.

### 16.5 The CNN and training loop, tied together

```python
import torch.nn as nn
import torch.optim as optim

class SimpleAudioCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.classifier(self.net(x))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleAudioCNN(n_classes=len(train_ds.label_to_idx)).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for x, y_idx in loader:
            x, y_idx = x.to(device), y_idx.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y_idx)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y_idx).sum().item()
            total += x.size(0)

    return total_loss / total, correct / total

for epoch in range(20):
    train_loss, train_acc = run_epoch(train_loader, train=True)
    val_loss, val_acc = run_epoch(val_loader, train=False)
    print(f"Epoch {epoch+1:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} "
          f"| val loss {val_loss:.3f} acc {val_acc:.3f}")
```

### 16.5 Notes on this design

- **`AdaptiveAvgPool2d(1)`** instead of `Flatten` after the last conv layer means the network accepts variable spatial dimensions — useful if you later relax the `fixed_frames` constraint.
- **`BatchNorm2d`** after each conv stabilizes training, especially important since mel-spectrogram magnitude ranges can vary a fair amount between clips even after per-sample normalization.
- **SpecAugment** (Module 16.2's `_spec_augment`) is applied only to the training set (`augment=True`), never validation — the same discipline as any other train-only augmentation.
- For genuinely large datasets, prefer **`torchaudio.transforms.MelSpectrogram`** computed directly on-GPU inside the training loop instead of librosa on CPU in `__getitem__` — it's differentiable, faster, and avoids the CPU/GPU pipeline bottleneck entirely. The librosa-based version here is the right choice for learning the mechanics and for small-to-medium datasets where CPU-side `num_workers` parallelism is enough.

---

## Module 17 — torchaudio: GPU-Side Transforms

Everything so far ran on CPU via librosa/NumPy. `torchaudio` reimplements the same transforms as differentiable PyTorch operations that can run directly on GPU, inside the training loop — removing the CPU-bound `__getitem__` bottleneck entirely once your dataset is large enough for that to matter.

```bash
pip install torchaudio
```

### 17.1 Loading audio with torchaudio

```python
import torchaudio

waveform, sr = torchaudio.load("example.wav")  # waveform: (channels, samples), still on CPU
print(waveform.shape, sr)
```

Unlike `librosa.load`, this keeps channels separate by default (shape `(channels, n_samples)`) and returns a `torch.Tensor` rather than a NumPy array — no conversion needed before feeding a model.

### 17.2 The transform objects

torchaudio transforms are `nn.Module` subclasses — you instantiate them once, then call them like any other layer. That's the key structural difference from librosa's function-call style, and it's what makes them movable to GPU and usable inside `nn.Sequential`.

```python
import torchaudio.transforms as T

mel_transform = T.MelSpectrogram(
    sample_rate=22050, n_fft=2048, hop_length=512, n_mels=128,
)
db_transform = T.AmplitudeToDB(stype="power")

mel_spec = mel_transform(waveform)        # (channels, n_mels, n_frames)
mel_spec_db = db_transform(mel_spec)
```

```python
mfcc_transform = T.MFCC(
    sample_rate=22050, n_mfcc=13,
    melkwargs={"n_fft": 2048, "hop_length": 512, "n_mels": 40},
)
mfccs = mfcc_transform(waveform)
```

### 17.3 Moving transforms to GPU

Because these are `nn.Module`s, `.to(device)` works exactly like it does for a model layer:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mel_transform = T.MelSpectrogram(sample_rate=22050, n_fft=2048, hop_length=512, n_mels=128).to(device)
db_transform = T.AmplitudeToDB(stype="power").to(device)

waveform_batch = waveform_batch.to(device)   # raw audio, moved to GPU first
mel_spec = mel_transform(waveform_batch)     # FFT computed on GPU
mel_spec_db = db_transform(mel_spec)
```

This is the structural shift from Module 16: instead of computing mel spectrograms on CPU inside `Dataset.__getitem__` (parallelized across `num_workers` processes), you move **raw waveforms** to GPU in batches and compute the spectrogram as part of the forward pass. For large batch sizes this is substantially faster, since the FFT itself runs as a batched GPU operation instead of `n_workers` CPU processes each doing one file at a time.

### 17.4 A waveform-only Dataset (spectrogram computed later, on GPU)

```python
class WaveformDataset(Dataset):
    def __init__(self, manifest_df, sr=22050, fixed_samples=22050 * 3, label_to_idx=None):
        self.df = manifest_df.reset_index(drop=True)
        self.sr = sr
        self.fixed_samples = fixed_samples  # fixed to a 3-second clip, e.g.

        if label_to_idx is None:
            labels = sorted(self.df["label"].unique())
            self.label_to_idx = {lab: i for i, lab in enumerate(labels)}
        else:
            self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform, file_sr = torchaudio.load(row["filepath"])

        if file_sr != self.sr:
            waveform = torchaudio.functional.resample(waveform, file_sr, self.sr)

        waveform = waveform.mean(dim=0, keepdim=True)  # collapse to mono: (1, n_samples)

        n_samples = waveform.shape[1]
        if n_samples < self.fixed_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.fixed_samples - n_samples))
        else:
            waveform = waveform[:, :self.fixed_samples]

        y_idx = self.label_to_idx[row["label"]]
        return waveform, y_idx
```

Notice how little work happens here compared to `MelSpectrogramDataset` in Module 16 — no FFT, no mel filterbank, just loading, resampling, and fixed-length padding. All of that is cheap, so `num_workers` can be small; the expensive spectral computation moves to the GPU step below.

### 17.5 Doing the spectral work as part of the model

The cleanest pattern: fold the transform pipeline into the model itself, as its first layers, so it's automatically applied on whichever device the model lives on and — importantly — is differentiable, meaning gradients could in principle flow back through the transform (relevant for tasks like learned front-ends or adversarial audio work; not needed for plain classification, but "free" once you structure it this way).

```python
class AudioCNNWithFrontend(nn.Module):
    def __init__(self, n_classes, sample_rate=22050, n_mels=128, n_fft=2048, hop_length=512):
        super().__init__()
        self.frontend = nn.Sequential(
            T.MelSpectrogram(
                sample_rate=sample_rate, n_fft=n_fft,
                hop_length=hop_length, n_mels=n_mels,
            ),
            T.AmplitudeToDB(stype="power"),
        )
        self.spec_augment = nn.Sequential(
            T.FrequencyMasking(freq_mask_param=12),
            T.TimeMasking(time_mask_param=16),
        )
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, waveform):
        x = self.frontend(waveform)               # (B, 1, n_mels, n_frames)
        if self.training:
            x = self.spec_augment(x)               # GPU-side SpecAugment, train-only
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-8)
        return self.classifier(self.net(x))
```

`T.FrequencyMasking` and `T.TimeMasking` are torchaudio's built-in SpecAugment operations — direct GPU replacements for the hand-written `_spec_augment` method in Module 16, and they respect `self.training` naturally if wrapped in the forward pass as shown (guarded manually here since these particular modules don't disable themselves in `.eval()` automatically the way `nn.Dropout` does).

### 17.6 Updated training loop

```python
model = AudioCNNWithFrontend(n_classes=len(train_ds.label_to_idx)).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

train_loader = DataLoader(
    WaveformDataset(train_df), batch_size=32, shuffle=True,
    num_workers=2, pin_memory=True, drop_last=True,
)

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for waveform, y_idx in loader:
            waveform, y_idx = waveform.to(device), y_idx.to(device)  # raw audio to GPU

            if train:
                optimizer.zero_grad()

            logits = model(waveform)          # mel spectrogram computed here, on GPU
            loss = criterion(logits, y_idx)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * waveform.size(0)
            correct += (logits.argmax(dim=1) == y_idx).sum().item()
            total += waveform.size(0)

    return total_loss / total, correct / total
```

### 17.7 When this matters, and when it doesn't

| Situation | Recommendation |
|---|---|
| Small dataset (hundreds–low thousands of clips), prototyping | librosa in `Dataset.__getitem__` (Module 16) — simpler, fewer moving parts, `num_workers` parallelism is enough |
| Large dataset, CPU feature extraction bottlenecks GPU utilization | torchaudio on-GPU (this module) — moves the bottleneck off the CPU entirely |
| Need gradients through the spectral transform (e.g. learned filterbanks, adversarial robustness work) | torchaudio — differentiability is a hard requirement librosa cannot provide (it operates on NumPy arrays, outside the autograd graph) |
| Need exact bit-for-bit reproducibility with a librosa-based reference implementation (e.g. matching a paper's preprocessing) | librosa — torchaudio's STFT/mel implementation is numerically very close but not guaranteed bit-identical to librosa's |

Both libraries wrap the same underlying mathematics (Module 15's windowing/STFT theory applies identically either way) — the choice is about where in your pipeline you want the computation to happen, not about which one is "more correct."

---

## Module 18 — Deploying: TorchScript and ONNX Export

Training produces a `nn.Module` tied to a live Python process, your exact PyTorch version, and (usually) a GPU. Deployment wants something smaller, faster to start, and ideally free of the Python/PyTorch dependency entirely. This module covers the two standard export paths — **TorchScript** (stay in the PyTorch ecosystem, run via `libtorch` in C++ or Python) and **ONNX** (portable across runtimes: ONNX Runtime, TensorRT, mobile, browsers via ONNX.js) — using the `AudioCNNWithFrontend` model from Module 17 as the running example, since exporting a model with the spectral transform baked in is the more useful (and more failure-prone) case than exporting a model that expects pre-computed features.

### 18.1 Two export strategies: tracing vs. scripting

**Tracing** (`torch.jit.trace`) runs the model once on example input and records the exact sequence of tensor operations that occurred. It's simple, but it **cannot capture control flow** (`if`/`for` that depends on tensor values or on `self.training`) — it only records what happened for that one input, and silently bakes in that specific path.

**Scripting** (`torch.jit.script`) parses the actual Python source of your model and compiles it directly, preserving control flow, loops, and conditionals. It requires your code to use a restricted, statically-typeable subset of Python (TorchScript), which sometimes means small rewrites.

```python
model.eval()  # always export in eval mode — BatchNorm/Dropout behave differently otherwise

example_waveform = torch.randn(1, 1, 22050 * 3)  # (batch, channel, samples), matching training shape

# Tracing
traced_model = torch.jit.trace(model, example_waveform)

# Scripting (needed here because forward() branches on self.training for SpecAugment)
scripted_model = torch.jit.script(model)
```

For `AudioCNNWithFrontend` specifically: the `if self.training:` branch around `spec_augment` in `forward()` is exactly the kind of control flow that **tracing will silently get wrong** — trace it in eval mode and the augmentation branch is simply gone from the traced graph forever, which happens to be what you want for deployment (you don't want SpecAugment applied at inference time) but is fragile and easy to get wrong by accident. Scripting is the more honest choice here since it preserves the actual logic and just happens to skip the training-only branch correctly at `.eval()` time.

### 18.2 Saving and loading the TorchScript model

```python
scripted_model.save("audio_cnn.pt")

# Elsewhere — no need for the original Python class definition at all
loaded_model = torch.jit.load("audio_cnn.pt")
loaded_model.eval()

with torch.no_grad():
    logits = loaded_model(example_waveform)
```

This is the key deployment win: `loaded_model` doesn't need `AudioCNNWithFrontend`'s class definition, your training script, or even the same Python environment structure — just `torch` (or `libtorch` in C++) and the `.pt` file.

### 18.3 Verifying the export didn't silently change behavior

Always compare outputs before and after export — export bugs are usually silent (no error, just wrong numbers), not loud.

```python
model.eval()
with torch.no_grad():
    original_output = model(example_waveform)
    scripted_output = scripted_model(example_waveform)

max_diff = (original_output - scripted_output).abs().max().item()
print(f"Max absolute difference: {max_diff:.8f}")
assert max_diff < 1e-5, "Exported model diverges from the original!"
```

### 18.4 Exporting to ONNX

ONNX gives you a runtime-agnostic graph format, useful when the deployment target isn't PyTorch/libtorch at all (e.g. serving via ONNX Runtime for lower latency, deploying to mobile via ONNX-compatible mobile runtimes, or running in-browser via ONNX.js).

```python
torch.onnx.export(
    model,
    example_waveform,
    "audio_cnn.onnx",
    input_names=["waveform"],
    output_names=["logits"],
    dynamic_axes={
        "waveform": {0: "batch_size"},   # allow variable batch size at inference
        "logits": {0: "batch_size"},
    },
    opset_version=17,   # torchaudio's STFT-based ops need a reasonably recent opset
)
```

A few things that commonly break this specific export, because of the `MelSpectrogram` frontend:

- **STFT/FFT operators need a sufficiently recent ONNX opset.** Older opsets (below ~14) don't support the FFT-family ops that `MelSpectrogram` compiles down to; if export fails with an unsupported-operator error, raising `opset_version` is usually the first fix.
- **The `if self.training:` branch is a problem for `torch.onnx.export` too** — like tracing, ONNX export traces execution (even when starting from a scripted module, in older PyTorch versions the ONNX exporter re-traces internally). Safest practice: export a version of the model with the SpecAugment branch removed entirely, since you never want it active at inference anyway.

```python
class AudioCNNInference(nn.Module):
    """Inference-only variant: no SpecAugment branch, so tracing/ONNX export
    can't get confused by control flow that will never run in production."""
    def __init__(self, trained_model):
        super().__init__()
        self.frontend = trained_model.frontend
        self.net = trained_model.net
        self.classifier = trained_model.classifier

    def forward(self, waveform):
        x = self.frontend(waveform)
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-8)
        return self.classifier(self.net(x))

inference_model = AudioCNNInference(model).eval()
torch.onnx.export(
    inference_model, example_waveform, "audio_cnn.onnx",
    input_names=["waveform"], output_names=["logits"],
    dynamic_axes={"waveform": {0: "batch_size"}, "logits": {0: "batch_size"}},
    opset_version=17,
)
```

### 18.5 Running the ONNX model

```python
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("audio_cnn.onnx", providers=["CPUExecutionProvider"])
# Use ["CUDAExecutionProvider", "CPUExecutionProvider"] if onnxruntime-gpu is installed

waveform_np = example_waveform.numpy()
onnx_logits = session.run(["logits"], {"waveform": waveform_np})[0]

# Cross-check against the original PyTorch model
with torch.no_grad():
    torch_logits = inference_model(example_waveform).numpy()

print("Max diff PyTorch vs ONNX:", np.abs(onnx_logits - torch_logits).max())
```

`onnxruntime` (`pip install onnxruntime`, or `onnxruntime-gpu` for CUDA) has no PyTorch dependency at all — this is the actual portability payoff: a Docker image or embedded device running the ONNX model needs `onnxruntime` and the `.onnx` file, nothing else.

### 18.6 Quantization (a brief pointer)

Both paths support post-training quantization to shrink the model and speed up CPU inference, at a small accuracy cost — worth knowing exists, likely overkill unless you're deploying to constrained hardware:

```python
# TorchScript, dynamic quantization (weights only, simplest option)
quantized_model = torch.quantization.quantize_dynamic(
    model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8,
)
```

```python
# ONNX
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("audio_cnn.onnx", "audio_cnn_quantized.onnx", weight_type=QuantType.QInt8)
```

### 18.7 Which path to choose

| Deployment target | Choose |
|---|---|
| Server-side, PyTorch/libtorch stack already in use | TorchScript |
| C++ application, no interest in ONNX Runtime specifically | TorchScript + `libtorch` |
| Cross-framework serving (ONNX Runtime, TensorRT), lowest CPU latency | ONNX |
| Mobile (via ONNX-compatible runtimes) or browser (ONNX.js) | ONNX |
| Need the absolute simplest path and are staying entirely in Python/PyTorch | Neither — just `torch.save(model.state_dict(), ...)` and load into the same class definition; skip export machinery entirely if there's no cross-language or cross-framework requirement |

Whichever path you pick, keep Section 18.3's numerical-equivalence check as a standing step in your deployment pipeline — an export that "succeeds" without erroring is not the same as an export that preserves model behavior, and the two most common ways this goes wrong (the `self.training` branch, and `eval()` vs `train()` mode for BatchNorm) are both silent failures, not exceptions.

---

## Module 19 — Streaming and Real-Time Inference

Everything so far assumes you have the whole clip in memory before processing. Real-time use (live transcription, live audio classification, a "listening" application) is a different problem: audio arrives continuously in small chunks, and you need predictions with low latency, using only audio that has already arrived — not the whole future clip.

### 19.1 Why this isn't just "run the batch pipeline on small pieces"

Three things break if you naively slice incoming audio into non-overlapping chunks and run the batch model on each chunk independently:

1. **Window edge effects.** A mel spectrogram computed on a short chunk in isolation has no context from before/after — an STFT frame near a chunk boundary is analyzing a windowed segment that got truncated at an artificial edge, not the edge of the actual sound. This shows up as spurious energy at chunk boundaries (the same spectral leakage from Module 15, now happening at every chunk edge instead of just at clip start/end).
2. **Loss of temporal context.** A CNN trained on 3-second clips (as in Modules 16–18) has learned to use patterns across that whole window; feeding it isolated 200ms fragments one at a time changes the input distribution it was trained on.
3. **Algorithmic latency vs. throughput are different constraints.** In batch processing you only care about total time to process everything. In streaming, you care about the delay between "a sound happened" and "the model told you about it" — this is bounded below by your window/hop parameters, not by how fast your hardware is.

### 19.2 The sliding buffer pattern

The standard approach: maintain a fixed-size **ring buffer** longer than one inference window, append new audio as it arrives, and re-run inference on the buffer's current contents at a fixed interval (the **hop**) — reusing most of the previous buffer's content each time rather than starting fresh.

```python
import numpy as np
from collections import deque

class StreamingBuffer:
    def __init__(self, buffer_seconds=3.0, sr=22050):
        self.sr = sr
        self.buffer_size = int(buffer_seconds * sr)
        self.buffer = np.zeros(self.buffer_size, dtype=np.float32)

    def push(self, new_chunk):
        """Append new audio, dropping the oldest samples to keep a fixed length —
        a simple ring buffer implemented via array shifting (fine at these sizes;
        use a proper circular index for very high sample rates / large buffers)."""
        n = len(new_chunk)
        if n >= self.buffer_size:
            self.buffer = new_chunk[-self.buffer_size:]
        else:
            self.buffer = np.concatenate([self.buffer[n:], new_chunk])

    def get_window(self):
        return self.buffer.copy()
```

Each time you want a fresh prediction, you run the model on `get_window()` — the same fixed-length shape your model was trained/exported for (Module 18's `example_waveform` shape), so no retraining or re-export is needed for streaming use specifically.

### 19.3 Choosing the update interval (hop) for real-time use

This is the streaming analogue of `hop_length` from Module 15, but at the level of whole-model inference rather than individual STFT frames:

- **Smaller hop** (re-run inference more often, e.g. every 250ms) → lower perceived latency, more compute, more redundant work (most of the buffer is unchanged between consecutive predictions).
- **Larger hop** (e.g. every 1s) → cheaper, but predictions feel laggy and short-duration events can be missed or smeared across two windows.

A reasonable default for interactive applications: buffer length 2–3 seconds (matching training), inference hop 200–500ms — meaning each new prediction reuses ~80-90% of the previous buffer's audio.

### 19.4 Capturing live audio

Using `sounddevice` (a common, simple cross-platform choice) with a callback-based stream — callbacks run on a dedicated audio thread, so keep them fast and non-blocking:

```python
import sounddevice as sd
import queue

audio_queue = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)  # e.g. buffer underrun warnings
    audio_queue.put(indata[:, 0].copy())  # mono; copy() because indata is reused by the driver

stream = sd.InputStream(
    samplerate=22050,
    channels=1,
    blocksize=int(22050 * 0.1),  # deliver ~100ms chunks
    callback=audio_callback,
)
```

The **callback itself must never block** — no model inference, no file I/O inside `audio_callback`. Push raw samples to a queue and do the actual work (buffering + inference) in a separate consumer loop or thread; violating this causes audible glitches/dropouts because the audio driver's callback deadline is real-time-critical.

### 19.5 The consumer loop: buffer + inference

```python
buffer = StreamingBuffer(buffer_seconds=3.0, sr=22050)

# From Module 18 — the exported inference-only model
loaded_model = torch.jit.load("audio_cnn.pt")
loaded_model.eval()

idx_to_label = {v: k for k, v in train_ds.label_to_idx.items()}

HOP_SECONDS = 0.3
samples_since_last_inference = 0
hop_samples = int(HOP_SECONDS * 22050)

with stream:
    print("Listening... Ctrl+C to stop.")
    try:
        while True:
            chunk = audio_queue.get()  # blocks until the next ~100ms chunk arrives
            buffer.push(chunk)
            samples_since_last_inference += len(chunk)

            if samples_since_last_inference >= hop_samples:
                samples_since_last_inference = 0
                window = buffer.get_window()
                x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,samples)

                with torch.no_grad():
                    logits = loaded_model(x)
                    pred_idx = logits.argmax(dim=1).item()
                    confidence = torch.softmax(logits, dim=1).max().item()

                print(f"{idx_to_label[pred_idx]} ({confidence:.2f})")
    except KeyboardInterrupt:
        print("Stopped.")
```

### 19.6 Reducing algorithmic latency further: causal models

The buffer approach above has an inherent latency floor equal to the buffer length itself (the model needs a full 3-second window before it can say anything about the most recent audio). If lower latency matters more than accuracy, two options:

- **Shorter training/inference window.** Retrain on 1-second clips instead of 3 — direct latency win, usually at some accuracy cost since less context is available.
- **Causal architectures** (causal convolutions, streaming-friendly RNN/Transformer variants) that produce a running prediction updated incrementally as new audio arrives, rather than requiring a full fixed window each time. This is a substantially bigger architectural change — standard in production speech recognition systems (e.g. streaming ASR), out of scope for this course, but worth knowing as the "real" solution once buffer-based latency becomes the bottleneck.

### 19.7 torchaudio's built-in streaming I/O

For streaming from files or devices without hand-rolling the callback/queue plumbing above, `torchaudio.io.StreamReader` (where available in your torchaudio version) provides chunked reading with built-in resampling:

```python
from torchaudio.io import StreamReader

streamer = StreamReader(src="example.wav")  # or a device string for live capture
streamer.add_basic_audio_stream(frames_per_chunk=int(22050 * 0.1), sample_rate=22050)

for (chunk,) in streamer.stream():
    # chunk: (frames_per_chunk, channels) tensor — feed into your StreamingBuffer as above
    buffer.push(chunk[:, 0].numpy())
```

This is mainly useful for streaming from files (simulating real-time playback, e.g. for testing your pipeline against a recorded clip) or from devices already supported by torchaudio's I/O backends, and saves you writing the `sounddevice` callback plumbing yourself when it applies.

### 19.8 Practical checklist for real-time audio pipelines

- **Never block the audio callback.** Push to a queue; do work elsewhere.
- **Measure end-to-end latency**, not just model inference time: buffer fill time + queue wait + inference time + any output/display delay all add up.
- **Handle buffer underruns gracefully** — `status` in the `sounddevice` callback flags them; decide whether to skip a prediction cycle or reuse the last known buffer state rather than crashing.
- **Run inference on CPU unless GPU transfer overhead is clearly worth it** — for small per-chunk models, the PCIe transfer + kernel launch overhead of moving a tiny tensor to GPU can exceed the compute time saved, especially at sub-second hop intervals. Benchmark both before assuming GPU is faster for your specific model size and hop rate.
- **Warm up the model** (run one dummy inference before starting the real stream) — first-call latency (CUDA context init, JIT warmup) can be much higher than steady-state latency, and you don't want that spike on your first real prediction.

---

## Module 20 — Multi-Class Streaming with Overlapping Sound Events

Everything through Module 19 assumed **one label per window** — the buffer contains exactly one sound class at a time, chosen via `argmax`. Real environments rarely work that way: a dog barks while a door closes while someone talks in the background, all at once. This is the **polyphonic sound event detection (SED)** problem, and it changes both the model's output layer and how you post-process a stream of predictions.

### 20.1 Multi-label instead of multi-class

The core change: instead of one softmax over mutually exclusive classes, use **one independent sigmoid per class** — each class gets its own yes/no decision, and any number of them can be active simultaneously.

```python
class PolyphonicAudioCNN(nn.Module):
    def __init__(self, n_classes, sample_rate=22050, n_mels=128, n_fft=2048, hop_length=512):
        super().__init__()
        self.frontend = nn.Sequential(
            T.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels),
            T.AmplitudeToDB(stype="power"),
        )
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, n_classes)  # same shape as before — the loss/activation differ

    def forward(self, waveform):
        x = self.frontend(waveform)
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-8)
        return self.classifier(self.net(x))  # raw logits — sigmoid applied at loss/inference time, not here
```

```python
criterion = nn.BCEWithLogitsLoss()  # instead of CrossEntropyLoss

# Labels are now multi-hot vectors, not single indices:
# y = [1, 0, 1, 0, 0]  <- classes 0 and 2 both active, not "class 0" xor "class 2"
```

`BCEWithLogitsLoss` treats each output unit as an independent binary classification, combining a sigmoid and binary cross-entropy in one numerically stable op — exactly what you want when class 0's presence tells you nothing about whether class 2 is also present.

### 20.2 Per-class thresholding, not `argmax`

At inference, you no longer pick the single highest-scoring class — you threshold each class's sigmoid output independently:

```python
with torch.no_grad():
    logits = model(waveform)
    probs = torch.sigmoid(logits)          # (batch, n_classes), each in [0, 1] independently
    active = (probs > 0.5)                 # per-class boolean, any number can be True
```

The threshold (0.5 here) is rarely optimal per class in practice — a class with few, easily-confused training examples often needs a higher threshold than a well-separated, common class. Tune per-class thresholds on a validation set (sweep 0.1–0.9, pick the value maximizing per-class F1) rather than using one global cutoff for every class.

### 20.3 Streaming multi-label predictions: the flicker problem

Running the Module 19 buffer-and-hop loop with a multi-label model surfaces a new failure mode that didn't matter in the single-class case: **flicker** — a class's sigmoid output oscillating just above and below the threshold between consecutive hops, producing a rapid on/off/on/off detection stream even though the real-world event is continuous.

The standard fix is **temporal smoothing** applied to the probability stream *before* thresholding, not after:

```python
from collections import deque

class SmoothedMultiLabelStream:
    def __init__(self, n_classes, smoothing_window=5, threshold=0.5):
        self.history = deque(maxlen=smoothing_window)
        self.threshold = threshold
        self.n_classes = n_classes

    def update(self, probs):
        """probs: (n_classes,) array of sigmoid outputs for the latest hop."""
        self.history.append(probs)
        smoothed = np.mean(self.history, axis=0)  # simple moving average across recent hops
        return smoothed > self.threshold
```

A moving average over the last 3–7 hops is a simple, effective baseline. More sophisticated options: an exponential moving average (weights recent hops more, reacts faster than a plain average), or requiring **N consecutive hops above threshold** before declaring an event active (a debounce pattern, common in hardware signal processing for exactly this reason) — trading detection latency for stability, the same kind of trade-off as `hop_length` itself in Module 19.

### 20.4 Onset/offset tracking per class

For applications that care about *when* an event started and stopped (not just "is it active right now"), track state transitions per class across the smoothed stream:

```python
class_state = {c: False for c in range(n_classes)}
event_log = []  # (class_idx, event_type, timestamp)

def update_events(smoothed_active, timestamp):
    for c in range(n_classes):
        was_active = class_state[c]
        is_active = bool(smoothed_active[c])
        if is_active and not was_active:
            event_log.append((c, "onset", timestamp))
        elif was_active and not is_active:
            event_log.append((c, "offset", timestamp))
        class_state[c] = is_active
```

This state-machine pattern — one independent on/off tracker per class — is the natural generalization of Module 19's single-class streaming loop to the polyphonic case: instead of one "current prediction," you maintain N independent boolean states updated every hop.

### 20.5 Handling severe class imbalance in overlapping data

Polyphonic datasets are usually far more imbalanced than single-label ones — background/ambient classes dominate, rare event classes (e.g. "glass breaking") appear in a tiny fraction of frames. Two standard mitigations, both cheap to add to the Module 20.1 setup:

```python
# Per-class positive weighting in the loss, inversely proportional to class frequency
pos_weight = torch.tensor([n_negative / n_positive for n_negative, n_positive in class_counts])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

```python
# Focal loss variant — down-weights easy (already well-classified) examples,
# focuses gradient on hard/rare cases. A common addition when pos_weight alone isn't enough.
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    focal_term = (1 - p_t) ** gamma
    return (alpha * focal_term * bce).mean()
```

---

## Module 21 — Evaluating Streaming Systems: Accuracy/Latency Trade-offs

A model's offline validation accuracy (Module 16's `run_epoch`) tells you almost nothing about how it will behave as a streaming system — it says nothing about detection latency, nothing about flicker, and nothing about how performance degrades as you push the hop interval down for lower latency. This module builds proper streaming-specific evaluation.

### 21.1 Why clip-level accuracy is the wrong metric here

Clip-level accuracy asks "was the argmax over the whole clip correct?" — a question that doesn't exist once you're producing a continuous stream of per-hop predictions against continuously-timestamped ground truth events. You need metrics defined over **time**, not over fixed clips.

### 21.2 Event-based evaluation with a collar

The standard approach (used in benchmarks like DCASE) is **event-based F1 with a collar**: a detected event is counted as a true positive if its onset falls within some tolerance window (the "collar," e.g. ±200ms) of a ground-truth event's onset, and similarly for offset.

```python
def match_events(predicted_events, ground_truth_events, onset_collar=0.2, offset_collar=0.2):
    """
    predicted_events, ground_truth_events: lists of (class_idx, onset_time, offset_time)
    Returns matched pairs, unmatched predictions (false positives),
    and unmatched ground truth (false negatives).
    """
    matched = []
    unmatched_gt = list(ground_truth_events)
    unmatched_pred = []

    for pred in predicted_events:
        pred_class, pred_onset, pred_offset = pred
        match = None
        for gt in unmatched_gt:
            gt_class, gt_onset, gt_offset = gt
            if gt_class != pred_class:
                continue
            if (abs(pred_onset - gt_onset) <= onset_collar and
                    abs(pred_offset - gt_offset) <= offset_collar):
                match = gt
                break
        if match is not None:
            matched.append((pred, match))
            unmatched_gt.remove(match)
        else:
            unmatched_pred.append(pred)

    return matched, unmatched_pred, unmatched_gt  # TPs, FPs, FNs respectively


def event_based_f1(predicted_events, ground_truth_events, **collar_kwargs):
    matched, fp, fn = match_events(predicted_events, ground_truth_events, **collar_kwargs)
    tp = len(matched)
    precision = tp / (tp + len(fp)) if (tp + len(fp)) > 0 else 0.0
    recall = tp / (tp + len(fn)) if (tp + len(fn)) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": len(fp), "fn": len(fn)}
```

This directly reuses the `event_log` structure from Module 20.4 (pair up onset/offset entries per class to build `predicted_events` in the `(class, onset, offset)` format this function expects).

### 21.3 Measuring detection latency directly

Separately from whether an event was detected at all, measure **how late** each detection was relative to the true onset — this is the number that actually tells you what a smaller hop or smoothing window buys you:

```python
def detection_latencies(matched_events):
    """matched_events: output of match_events — list of (predicted, ground_truth) pairs."""
    latencies = []
    for pred, gt in matched_events:
        _, pred_onset, _ = pred
        _, gt_onset, _ = gt
        latencies.append(pred_onset - gt_onset)  # positive = detected late, negative = detected early
    return np.array(latencies)

latencies = detection_latencies(matched)
print(f"Median latency: {np.median(latencies)*1000:.0f} ms")
print(f"95th percentile latency: {np.percentile(latencies, 95)*1000:.0f} ms")
```

Report the median *and* a high percentile (95th) — median latency can look fine while a meaningful fraction of detections are unacceptably slow, which the median alone hides.

### 21.4 The actual trade-off curve: sweeping hop length and smoothing window

The point of a streaming system's evaluation isn't a single accuracy number — it's understanding the curve you're operating on. Run your full Module 19–20 pipeline (buffer → model → smoothing → event tracking) against a labeled evaluation set, once per configuration, and plot the result:

```python
results = []
for hop_seconds in [0.1, 0.2, 0.3, 0.5, 1.0]:
    for smoothing_window in [1, 3, 5, 9]:
        # Run the full streaming simulation with this configuration
        # (pseudocode — wire up to your actual buffer/model/smoothing/event-tracking code)
        predicted_events = simulate_streaming(
            eval_audio, hop_seconds=hop_seconds, smoothing_window=smoothing_window,
        )
        metrics = event_based_f1(predicted_events, ground_truth_events)
        latencies = detection_latencies(
            match_events(predicted_events, ground_truth_events)[0]
        )
        results.append({
            "hop_seconds": hop_seconds,
            "smoothing_window": smoothing_window,
            "f1": metrics["f1"],
            "median_latency_ms": np.median(latencies) * 1000 if len(latencies) else None,
        })

results_df = pd.DataFrame(results)
```

```python
import matplotlib.pyplot as plt

for smoothing_window, group in results_df.groupby("smoothing_window"):
    plt.plot(group["median_latency_ms"], group["f1"], marker="o", label=f"smoothing={smoothing_window}")

plt.xlabel("Median Detection Latency (ms)")
plt.ylabel("Event-based F1")
plt.title("Accuracy vs. Latency Trade-off")
plt.legend(title="Smoothing window (hops)")
plt.show()
```

This is the plot that actually answers the question this module is named for: it shows you, concretely, what F1 you give up to buy each additional 100ms of latency reduction — the real-world decision every streaming deployment has to make, and one that a single offline accuracy number can never tell you.

### 21.5 Real-time factor (RTF): can it actually keep up?

Separately from detection quality, confirm the pipeline runs fast enough to be real-time at all — if processing one hop's worth of audio takes longer than the hop interval itself, the system falls permanently behind regardless of how good the model is:

```python
import time

def measure_rtf(model, buffer_seconds, n_trials=50, device="cpu"):
    dummy_input = torch.randn(1, 1, int(buffer_seconds * 22050)).to(device)
    model = model.to(device).eval()

    # Warm up (Module 19.8 — first-call latency is not representative)
    with torch.no_grad():
        for _ in range(5):
            model(dummy_input)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_trials):
            model(dummy_input)
    elapsed = time.perf_counter() - start

    processing_time_per_call = elapsed / n_trials
    rtf = processing_time_per_call / buffer_seconds
    return rtf  # < 1.0 means faster than real-time; >= 1.0 means it cannot keep up

rtf = measure_rtf(loaded_model, buffer_seconds=3.0)
print(f"RTF: {rtf:.3f} ({'OK for real-time' if rtf < 1.0 else 'TOO SLOW'})")
```

An RTF comfortably below 1.0 (a common target is well under 0.5, leaving headroom for other work happening on the same machine — audio capture, UI, logging) confirms the *hardware/model* side is fine; Section 21.4's curve then tells you the *accuracy* cost of whatever hop/smoothing configuration you actually choose within that headroom.

---

## Where to Go Next

- **`librosa.decompose`** — non-negative matrix factorization (NMF) for source separation beyond HPSS.
- **Constant-Q Transform (`librosa.cqt`)** — better frequency resolution at low frequencies than STFT, standard for music/pitch analysis.
- **`torchaudio`** — for GPU-accelerated, differentiable versions of many of these transforms when building end-to-end deep learning pipelines (librosa's transforms are CPU/NumPy-only).
- **Official docs and examples:** https://librosa.org/doc/latest/index.html — the "Advanced examples" gallery is a good next stop once you're comfortable with everything above.
