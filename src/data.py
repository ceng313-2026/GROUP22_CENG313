import ast
import os
import warnings

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from tqdm import tqdm

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object


EL_SILENCIO_LAT = 6.76
EL_SILENCIO_LON = -74.21


def load_data(csv_path="train.csv"):
    return pd.read_csv(csv_path)


def preprocess_metadata(df, top_n=5):
    top_species = df["primary_label"].value_counts().head(top_n).index.tolist()
    df_sub = df[df["primary_label"].isin(top_species)].copy()
    features = ["latitude", "longitude", "rating"]
    df_sub = df_sub.dropna(subset=features)
    return df_sub[features], df_sub["primary_label"]


def get_top_species_split(df, top_n=5, test_size=0.2, random_state=42, drop_na_geo=True):
    """
    Creates a stratified train/validation split for the top-N most frequent species.
    With top_n=5, test_size=0.2, random_state=42, drop_na_geo=True, this matches
    the exact held-out validation split used in Assignment 1 (764 samples).
    """
    top_species = df["primary_label"].value_counts().head(top_n).index.tolist()
    df_sub = df[df["primary_label"].isin(top_species)].copy()
    if drop_na_geo:
        df_sub = df_sub.dropna(subset=["latitude", "longitude", "rating"]).copy()

    df_sub = df_sub.reset_index(drop=True)
    classes = sorted(top_species)
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df_sub["target"] = df_sub["primary_label"].map(label_to_idx)

    train_df, val_df = train_test_split(
        df_sub,
        test_size=test_size,
        random_state=random_state,
        stratify=df_sub["target"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        label_to_idx,
        idx_to_label,
    )


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _count_list_column(series):
    counts = []
    for val in series.fillna("[]"):
        if isinstance(val, list):
            items = [x for x in val if str(x).strip() != ""]
            counts.append(len(items))
        else:
            try:
                parsed = ast.literal_eval(str(val))
                if isinstance(parsed, list):
                    items = [x for x in parsed if str(x).strip() != ""]
                    counts.append(len(items))
                else:
                    counts.append(0)
            except (ValueError, SyntaxError):
                counts.append(0)
    return np.array(counts, dtype=np.float32)


def engineer_metadata_features(df, fit_stats=None):
    """
    Builds engineered tabular features from recording metadata without data leakage.
    Pass fit_stats=None on training data, then reuse the returned fit_stats on validation data.
    """
    out = pd.DataFrame(index=df.index)

    lat = df["latitude"].astype(float)
    lon = df["longitude"].astype(float)
    rating = df["rating"].astype(float)

    if fit_stats is None:
        fit_stats = {
            "lat_median": float(lat.median()),
            "lon_median": float(lon.median()),
            "rating_median": float(rating.median()),
            "collections": sorted(df["collection"].fillna("UNKNOWN").unique().tolist()),
            "author_counts": df["author"].fillna("UNKNOWN").value_counts().to_dict(),
        }

    out["lat_missing"] = lat.isna().astype(np.float32)
    out["lon_missing"] = lon.isna().astype(np.float32)
    lat_filled = lat.fillna(fit_stats["lat_median"])
    lon_filled = lon.fillna(fit_stats["lon_median"])
    rating_filled = rating.fillna(fit_stats["rating_median"])

    out["latitude"] = lat_filled
    out["longitude"] = lon_filled
    out["rating"] = rating_filled
    out["is_unrated"] = (rating_filled == 0.0).astype(np.float32)
    out["is_high_rating"] = (rating_filled >= 4.0).astype(np.float32)

    out["dist_to_el_silencio_km"] = _haversine_km(
        lat_filled.values, lon_filled.values, EL_SILENCIO_LAT, EL_SILENCIO_LON
    )
    out["lat_rad_sin"] = np.sin(np.radians(lat_filled))
    out["lat_rad_cos"] = np.cos(np.radians(lat_filled))
    out["lon_rad_sin"] = np.sin(np.radians(lon_filled))
    out["lon_rad_cos"] = np.cos(np.radians(lon_filled))
    out["lat_x_lon"] = lat_filled * lon_filled

    if "secondary_labels" in df.columns:
        out["num_secondary_labels"] = _count_list_column(df["secondary_labels"])
        out["has_secondary_label"] = (out["num_secondary_labels"] > 0).astype(np.float32)

    if "type" in df.columns:
        out["num_call_types"] = _count_list_column(df["type"])
        type_str = df["type"].fillna("").astype(str).str.lower()
        out["is_song"] = type_str.str.contains("song").astype(np.float32)
        out["is_call"] = type_str.str.contains("call").astype(np.float32)

    if "collection" in df.columns:
        col_vals = df["collection"].fillna("UNKNOWN")
        for c in fit_stats["collections"]:
            out[f"collection_{c}"] = (col_vals == c).astype(np.float32)

    if "author" in df.columns:
        author_freq = df["author"].fillna("UNKNOWN").map(fit_stats["author_counts"]).fillna(0)
        out["author_log_freq"] = np.log1p(author_freq.astype(np.float32))

    return out, fit_stats


def compute_melspec(audio_path, sr=32000, n_mels=128, fmin=50, fmax=14000):
    y, _ = librosa.load(audio_path, sr=sr)
    melspec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    return y, sr, librosa.power_to_db(melspec, ref=np.max)


def load_audio_clip(audio_path, sr=32000, duration=5.0, random_crop=False):
    """
    Loads an audio file at 32 kHz and returns a fixed-length clip.
    If shorter than target duration, loops/pads the signal.
    If longer, selects either a random crop (training) or the highest-energy
    5-second window (validation/inference).
    """
    target_len = int(sr * duration)
    try:
        y, file_sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, _ = librosa.load(audio_path, sr=sr, mono=True)

    if len(y) == 0:
        return np.zeros(target_len, dtype=np.float32)

    if len(y) < target_len:
        n_repeats = int(np.ceil(target_len / len(y)))
        y = np.tile(y, n_repeats)[:target_len]
    elif len(y) > target_len:
        if random_crop:
            start = np.random.randint(0, len(y) - target_len + 1)
            y = y[start : start + target_len]
        else:
            # Pick the 5-second window with highest RMS energy to avoid leading silence
            step = max(sr // 2, 1)
            best_start = 0
            best_energy = -1.0
            for start in range(0, len(y) - target_len + 1, step):
                chunk = y[start : start + target_len]
                energy = float(np.mean(chunk * chunk))
                if energy > best_energy:
                    best_energy = energy
                    best_start = start
            y = y[best_start : best_start + target_len]

    return y.astype(np.float32)


def waveform_to_melspec(
    y,
    sr=32000,
    n_mels=128,
    n_fft=1024,
    hop_length=512,
    fmin=50,
    fmax=14000,
):
    melspec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(melspec, ref=np.max)
    min_val = log_mel.min()
    max_val = log_mel.max()
    if max_val - min_val > 1e-6:
        log_mel = (log_mel - min_val) / (max_val - min_val)
    else:
        log_mel = np.zeros_like(log_mel)
    return log_mel.astype(np.float32)


def extract_acoustic_features(audio_path, sr=32000, duration=5.0, n_mfcc=20):
    """
    Extracts a 54-dimensional vector of summary acoustic features from a 5s audio clip.
    """
    n_features = n_mfcc * 2 + 14
    if not os.path.exists(audio_path):
        return np.zeros(n_features, dtype=np.float32)

    try:
        y = load_audio_clip(audio_path, sr=sr, duration=duration, random_crop=False)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        rms = librosa.feature.rms(y=y)[0]
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)

        feats = np.concatenate(
            [
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                [
                    np.mean(centroid),
                    np.std(centroid),
                    np.mean(bandwidth),
                    np.std(bandwidth),
                    np.mean(rolloff),
                    np.std(rolloff),
                    np.mean(flatness),
                    np.std(flatness),
                    np.mean(zcr),
                    np.std(zcr),
                    np.mean(rms),
                    np.std(rms),
                    np.mean(chroma),
                    np.std(chroma),
                ],
            ]
        )
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        return np.zeros(n_features, dtype=np.float32)


def get_acoustic_feature_names(n_mfcc=20):
    names = [f"mfcc_mean_{i}" for i in range(n_mfcc)]
    names += [f"mfcc_std_{i}" for i in range(n_mfcc)]
    names += [
        "centroid_mean",
        "centroid_std",
        "bandwidth_mean",
        "bandwidth_std",
        "rolloff_mean",
        "rolloff_std",
        "flatness_mean",
        "flatness_std",
        "zcr_mean",
        "zcr_std",
        "rms_mean",
        "rms_std",
        "chroma_mean",
        "chroma_std",
    ]
    return names


def extract_acoustic_dataset(
    df,
    audio_dir,
    sr=32000,
    duration=5.0,
    n_jobs=-1,
    cache_path=None,
):
    """
    Extracts classical acoustic features for all recordings in df using parallel workers.
    """
    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path)
        if cached.shape[0] == len(df):
            return pd.DataFrame(cached, columns=get_acoustic_feature_names(), index=df.index)

    paths = [os.path.join(audio_dir, fn) for fn in df["filename"].values]
    feats = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(extract_acoustic_features)(p, sr=sr, duration=duration)
        for p in tqdm(paths, desc="Extracting acoustic features")
    )
    mat = np.vstack(feats).astype(np.float32)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, mat)

    return pd.DataFrame(mat, columns=get_acoustic_feature_names(), index=df.index)


def precompute_spectrograms(
    df,
    audio_dir,
    cache_path,
    sr=32000,
    duration=5.0,
    n_mels=128,
    n_jobs=-1,
):
    """
    Precomputes and saves log-Mel spectrograms as float16 numpy array for fast CNN training.
    """
    if os.path.exists(cache_path):
        specs = np.load(cache_path)
        if specs.shape[0] == len(df):
            return specs

    paths = [os.path.join(audio_dir, fn) for fn in df["filename"].values]

    def _one_spec(p):
        if not os.path.exists(p):
            return np.zeros((n_mels, 313), dtype=np.float16)
        y = load_audio_clip(p, sr=sr, duration=duration, random_crop=False)
        spec = waveform_to_melspec(y, sr=sr, n_mels=n_mels)
        return spec.astype(np.float16)

    specs = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_one_spec)(p) for p in tqdm(paths, desc="Computing spectrograms")
    )
    arr = np.stack(specs, axis=0)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, arr)
    return arr


def apply_spec_augment(spec, num_time_masks=2, num_freq_masks=2, max_time_pct=0.12, max_freq_pct=0.12):
    """
    Applies SpecAugment (time and frequency masking) on a 2D spectrogram array (freq, time).
    """
    aug = spec.copy()
    n_mels, n_frames = aug.shape
    max_f = max(1, int(n_mels * max_freq_pct))
    max_t = max(1, int(n_frames * max_time_pct))

    for _ in range(num_freq_masks):
        f = np.random.randint(0, max_f)
        f0 = np.random.randint(0, max(1, n_mels - f))
        aug[f0 : f0 + f, :] = 0.0

    for _ in range(num_time_masks):
        t = np.random.randint(0, max_t)
        t0 = np.random.randint(0, max(1, n_frames - t))
        aug[:, t0 : t0 + t] = 0.0

    return aug


class BirdSpectrogramDataset(Dataset):
    """
    PyTorch Dataset serving 3-channel log-Mel spectrograms with optional SpecAugment.
    """

    def __init__(self, spectrograms, labels, augment=False):
        self.spectrograms = spectrograms
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        spec = self.spectrograms[idx].astype(np.float32)
        if self.augment:
            spec = apply_spec_augment(spec)
            # Random small gain/brightness jitter
            gain = np.random.uniform(0.9, 1.1)
            spec = np.clip(spec * gain, 0.0, 1.0)

        # Repeat 1-channel spectrogram across 3 channels for pretrained vision backbones
        img = np.stack([spec, spec, spec], axis=0)
        return torch.from_numpy(img), torch.tensor(self.labels[idx], dtype=torch.long)
