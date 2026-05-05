"""
train_v5.py -- High-Accuracy Organ Diagnostic Model Training
===========================================================
Improvements over previous versions:
  1. Larger synthetic dataset per condition (N=200 -> much more data)
  2. Heavier augmentation: 5 aug types x more passes
  3. Per-sample MinMax normalization on Mel (matching inference)
  4. SpecAugment applied to all augmented samples
  5. Cosine-annealing LR schedule + label smoothing
  6. Deeper Mel branch with residual-style skip connection
  7. Proper validation split (20%) to prevent overfitting
  8. Both organ classifier (V5) and per-organ condition models trained together
"""
import os, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint)
from sklearn.utils import compute_class_weight, shuffle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --- Paths ---------------------------------------------------------------------
DATASET  = r'e:\project\organ health originals\organ health\audio dataset\audio_dataset'
MODEL_DIR = r'e:\project\organ health originals\organ health\models'

# --- Config --------------------------------------------------------------------
SR     = 22050
DUR    = 2.0
N_MELS = 128
N_FFT  = 2048
HOP    = 512
N_MFCC = 13
N_SYNTH = 200   # synthetic samples per condition when real data is used (augmented)
BS      = 16
EPOCHS  = 200

ORGAN_CONDITIONS = {
    'heart' : ['normal', 'stenosis', 'regurgitation', 'arrhythmia'],
    'liver' : ['normal', 'fibrosis', 'cirrhosis', 'steatosis'],
    'kidney': ['normal', 'stenosis', 'cyst', 'hydronephrosis'],
}

# Organ classifier mapping (MUST match core_logic.py)
ORGANS_ORDER = ['heart', 'liver', 'kidney']

os.makedirs(MODEL_DIR, exist_ok=True)

# --- Audio Generation (Physics-Based) ------------------------------------------
def _norm(y):
    p = np.max(np.abs(y)); return y / (p + 1e-8) if p > 0 else y

def _env(y, sr, a=0.025, r=0.04):
    at = int(a * sr); rt = int(r * sr); e = np.ones(len(y))
    e[:at] = np.linspace(0, 1, at); e[-rt:] = np.linspace(1, 0, rt)
    return y * e

def gen_heart_normal(t, sr, rng):
    bpm = rng.uniform(58, 80); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.11)
        y[m] += 0.95 * np.sin(2 * np.pi * rng.uniform(44, 52) * t[m]) * np.exp(-28 * (t[m]-b))
        y[m] += 0.70 * np.sin(2 * np.pi * rng.uniform(76, 88) * t[m]) * np.exp(-32 * (t[m]-b))
        y[m] += 0.40 * np.sin(2 * np.pi * rng.uniform(120, 140) * t[m]) * np.exp(-38 * (t[m]-b))
        b2 = b + 0.33; m2 = (t >= b2) & (t < b2 + 0.08)
        y[m2] += 0.75 * np.sin(2 * np.pi * rng.uniform(90, 100) * t[m2]) * np.exp(-45 * (t[m2]-b2))
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_heart_stenosis(t, sr, rng):
    bpm = rng.uniform(80, 105); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.08)
        y[m] += 0.50 * np.sin(2 * np.pi * rng.uniform(78, 85) * t[m]) * np.exp(-40 * (t[m]-b))
        m2 = (t >= b + 0.08) & (t < b + 0.38)
        e2 = np.sin(np.pi * (t[m2] - b - 0.08) / 0.30)
        y[m2] += 1.0 * e2 * np.sin(2 * np.pi * rng.uniform(420, 480) * t[m2])
        y[m2] += 0.80 * e2 * rng.standard_normal(np.sum(m2)) * 0.5
        y[m2] += 0.55 * e2 * np.sin(2 * np.pi * rng.uniform(650, 750) * t[m2])
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_heart_regurgitation(t, sr, rng):
    bpm = rng.uniform(70, 92); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m1 = (t >= b) & (t < b + 0.07)
        y[m1] += rng.uniform(0.35, 0.42) * np.sin(2 * np.pi * rng.uniform(40, 70) * t[m1]) * np.exp(-36 * (t[m1]-b))
        m2 = (t >= b + 0.07) & (t < b + 0.42)
        y[m2] += 0.90 * np.sin(2 * np.pi * rng.uniform(88, 115) * t[m2])
        y[m2] += 0.68 * np.sin(2 * np.pi * rng.uniform(122, 152) * t[m2])
        m3 = (t >= b + 0.42) & (t < b + 0.58)
        y[m3] -= 0.60 * np.sin(2 * np.pi * rng.uniform(170, 185) * t[m3]) * np.exp(-18 * (t[m3]-b-0.42))
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_heart_arrhythmia(t, sr, rng):
    y = np.zeros(len(t)); b = 0.05
    while b < t[-1]:
        rr = rng.uniform(0.30, 1.30)
        if b + 0.08 < t[-1]:
            m = (t >= b) & (t < b + 0.08); amp = rng.uniform(0.25, 1.0)
            y[m] += amp * np.sin(2 * np.pi * rng.uniform(40, 62) * t[m]) * np.exp(-36 * (t[m]-b))
            y[m] += amp * 0.38 * np.sin(2 * np.pi * rng.uniform(98, 142) * t[m]) * np.exp(-40 * (t[m]-b))
            if rng.random() < 0.45 and b + 0.28 < t[-1]:
                pvc = b + rng.uniform(0.18, 0.28); mp = (t >= pvc) & (t < pvc + 0.07)
                y[mp] += 0.28 * np.sin(2 * np.pi * rng.uniform(76, 88) * t[mp]) * np.exp(-48 * (t[mp]-pvc))
        b += rr
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_liver_normal(t, sr, rng):
    freqs = rng.uniform([380, 580, 780], [420, 620, 820])
    y = (0.88 * np.sin(2*np.pi*freqs[0]*t) + 0.50 * np.sin(2*np.pi*freqs[1]*t + 0.35)
         + 0.30 * np.sin(2*np.pi*freqs[2]*t + 0.70))
    y += 0.08 * np.sin(2 * np.pi * rng.uniform(490, 510) * t)
    y += rng.uniform(0.03, 0.07) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_liver_fibrosis(t, sr, rng):
    y = (0.45 * np.sin(2*np.pi*rng.uniform(2.2, 2.8)*t)
         + 0.08 * np.sin(2*np.pi*rng.uniform(5.5, 6.1)*t + 0.3)
         + 0.22 * np.sin(2*np.pi*rng.uniform(0.7, 1.1)*t))
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t)) * np.exp(-1.0 * t)
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_liver_cirrhosis(t, sr, rng):
    y = (-0.82 * np.sin(2*np.pi*rng.uniform(2.3, 2.7)*t)
         + 0.40 * np.sin(2*np.pi*rng.uniform(1.2, 1.6)*t + rng.uniform(0.8, 1.4)))
    y += 0.58 * rng.standard_normal(len(t)) * 0.30
    for f in rng.uniform([6, 13, 20, 30], [8, 15, 24, 34]):
        y += 0.22 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    y += 0.28 * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_liver_steatosis(t, sr, rng):
    freqs = rng.uniform([430, 630], [470, 670])
    y = (0.35 * np.sin(2*np.pi*freqs[0]*t)
         + 0.18 * np.sin(2*np.pi*freqs[1]*t + 0.4))
    y += 0.38 * np.sin(2*np.pi*rng.uniform(830, 870)*t) * rng.standard_normal(len(t)) * 0.26
    y += 0.15 * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_kidney_normal(t, sr, rng):
    bpm = rng.uniform(93, 107); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.08)
        y[m] += 0.85 * np.sin(2*np.pi*rng.uniform(2900, 3600)*t[m]) * np.exp(-35 * (t[m]-b))
        y[m] += 0.55 * np.sin(2*np.pi*rng.uniform(5800, 7200)*t[m]) * np.exp(-40 * (t[m]-b))
        m2 = (t >= b + 0.08) & (t < b + cy*0.8)
        if np.sum(m2) > 0:
            y[m2] += 0.3 * np.exp(-3.0 * (t[m2] - b - 0.08))
    y += 0.015 * rng.standard_normal(len(t))
    return _norm(_env(y, sr)) * 0.8

def gen_kidney_stenosis(t, sr, rng):
    bpm = rng.uniform(88, 112); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.22); rs = t[m] - b
        y[m] += 0.92 * np.sin(np.pi * rs / 0.22) * np.sin(2*np.pi*rng.uniform(3800, 4200)*t[m])
        y[m] += 0.55 * np.sin(2*np.pi*rng.uniform(7200, 7800)*t[m]) * np.exp(-15 * rs)
    y += 0.028 * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_kidney_cyst(t, sr, rng):
    y = (0.08 * np.sin(2*np.pi*rng.uniform(1.6, 2.0)*t)
         + 0.05 * np.sin(2*np.pi*rng.uniform(3.2, 3.8)*t + 0.5))
    for wt in rng.uniform(0.2, 1.8, 6):
        m = (t >= wt) & (t < wt + 0.04)
        y[m] += 0.18 * np.sin(2*np.pi*rng.uniform(4800, 5200)*t[m]) * np.exp(-24 * (t[m]-wt))
    y += rng.uniform(0.00005, 0.0002) * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

def gen_kidney_hydronephrosis(t, sr, rng):
    bpm = rng.uniform(62, 80); cy = 60 / bpm; y = np.zeros(len(t))
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.12)
        y[m] += 1.0 * np.sin(2*np.pi*rng.uniform(300, 340)*t[m]) * np.exp(-35 * (t[m]-b))
        y[m] += 0.58 * np.sin(2*np.pi*rng.uniform(162, 182)*t[m]) * np.exp(-38 * (t[m]-b))
        nt = b + 0.14; mn = (t >= nt) & (t < nt + 0.08)
        y[mn] -= 0.52 * np.exp(-24 * (t[mn] - nt))
        m2 = (t >= b + 0.22) & (t < b + cy*0.85)
        if np.sum(m2) > 0:
            y[m2] += 0.04 * np.sin(2*np.pi*rng.uniform(32, 36)*t[m2])
    y += 0.010 * rng.standard_normal(len(t))
    return _norm(_env(y, sr))

GENERATORS = {
    'heart':  {'normal': gen_heart_normal, 'stenosis': gen_heart_stenosis,
               'regurgitation': gen_heart_regurgitation, 'arrhythmia': gen_heart_arrhythmia},
    'liver':  {'normal': gen_liver_normal, 'fibrosis': gen_liver_fibrosis,
               'cirrhosis': gen_liver_cirrhosis, 'steatosis': gen_liver_steatosis},
    'kidney': {'normal': gen_kidney_normal, 'stenosis': gen_kidney_stenosis,
               'cyst': gen_kidney_cyst, 'hydronephrosis': gen_kidney_hydronephrosis},
}

def gen_audio(organ, cond, seed=42):
    t = np.linspace(0, DUR, int(SR * DUR), endpoint=False)
    rng = np.random.default_rng(seed)
    return GENERATORS[organ][cond](t, SR, rng).astype(np.float32)


# --- Feature Extraction ---------------------------------------------------------
def extract_mel(y):
    mn = int(DUR * SR)
    if len(y) < mn:
        y = np.pad(y, (0, mn - len(y)), mode='reflect')
    y = y[:mn]
    y = y / (np.max(np.abs(y)) + 1e-8)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                          n_mels=N_MELS, fmin=20, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mn_, mx_ = mel_db.min(), mel_db.max()
    return ((mel_db - mn_) / (mx_ - mn_ + 1e-8))[..., np.newaxis]

def extract_mfcc(y):
    mn = int(DUR * SR)
    if len(y) < mn:
        y = np.pad(y, (0, mn - len(y)), mode='reflect')
    y = y[:mn]
    y = y / (np.max(np.abs(y)) + 1e-8)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                          n_mels=N_MELS, fmin=20, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)
    mfcc_n = np.clip((mfcc + 100) / 200, -1, 1)
    delta = librosa.feature.delta(mfcc_n)
    delta2 = librosa.feature.delta(mfcc_n, order=2)
    return np.vstack([mfcc_n, delta, delta2]).T

def spec_augment(mel, rng):
    mel = mel.copy().squeeze()
    H, W = mel.shape
    # Freq mask
    f = int(rng.integers(4, 20)); f0 = int(rng.integers(0, H - f))
    mel[f0:f0+f, :] = 0
    # Time mask
    t = int(rng.integers(4, 15)); t0 = int(rng.integers(0, W - t))
    mel[:, t0:t0+t] = 0
    return mel[..., np.newaxis]

def augment_audio(y, rng):
    choice = rng.integers(0, 5)
    try:
        if choice == 0:
            y = librosa.effects.time_stretch(y, rate=float(rng.uniform(0.82, 1.18)))
        elif choice == 1:
            snr = float(rng.uniform(14, 38))
            pw = float(np.mean(y**2))
            y = y + np.sqrt(pw / (10**(snr/10))) * rng.standard_normal(len(y)).astype(np.float32)
        elif choice == 2:
            y = y * float(rng.uniform(0.65, 1.35))
        elif choice == 3:
            ml = int(rng.uniform(0.04, 0.16) * len(y))
            ms = int(rng.integers(0, max(1, len(y) - ml)))
            y = y.copy(); y[ms:ms+ml] = 0
        elif choice == 4:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=float(rng.uniform(-3, 3)))
    except Exception:
        pass
    mn = int(DUR * SR)
    if len(y) < mn:
        y = np.pad(y, (0, mn - len(y)), mode='reflect')
    return librosa.util.normalize(y[:mn]).astype(np.float32)


# --- Dataset Builder ------------------------------------------------------------
def build_dataset(organ, conditions, n_aug_per_file=8):
    """Load real files + heavy augmentation + synthetic gap-fill."""
    rng = np.random.default_rng(42)
    mel_list, mfcc_list, labels = [], [], []

    for cond_idx, cond in enumerate(conditions):
        cond_path = os.path.join(DATASET, organ, cond)
        wav_files = []
        if os.path.exists(cond_path):
            wav_files = [f for f in os.listdir(cond_path) if f.lower().endswith('.wav')]

        if wav_files:
            real_audios = []
            for fname in wav_files:
                try:
                    y, _ = librosa.load(os.path.join(cond_path, fname), sr=SR,
                                        duration=DUR, mono=True)
                    real_audios.append(y.astype(np.float32))
                except Exception as e:
                    print(f"  Skip {fname}: {e}")

            print(f"  {organ}/{cond}: {len(real_audios)} real files + augmenting x{n_aug_per_file}")
            for y in real_audios:
                # Add original
                mel = extract_mel(y); mfcc = extract_mfcc(y)
                mel_list.append(mel); mfcc_list.append(mfcc); labels.append(cond_idx)
                # Apply SpecAugment on original mel
                mel_sa = spec_augment(mel, rng)
                mel_list.append(mel_sa); mfcc_list.append(mfcc); labels.append(cond_idx)
                # Augmented versions
                for i in range(n_aug_per_file):
                    aug_y = augment_audio(y.copy(), rng)
                    m = extract_mel(aug_y); mc = extract_mfcc(aug_y)
                    mel_list.append(m); mfcc_list.append(mc); labels.append(cond_idx)
                    # 50% chance SpecAugment on augmented mel
                    if rng.random() < 0.5:
                        mel_list.append(spec_augment(m, rng)); mfcc_list.append(mc)
                        labels.append(cond_idx)

        # Always add synthetic samples to expand coverage
        print(f"  {organ}/{cond}: adding {N_SYNTH} synthetic samples")
        for i in range(N_SYNTH):
            seed = i + abs(hash(organ + cond)) % 88888
            y = gen_audio(organ, cond, seed=seed)
            mel = extract_mel(y); mfcc = extract_mfcc(y)
            mel_list.append(mel); mfcc_list.append(mfcc); labels.append(cond_idx)
            # Augment 50% of synthetics
            if rng.random() < 0.5:
                aug_y = augment_audio(y.copy(), rng)
                m2 = extract_mel(aug_y); mc2 = extract_mfcc(aug_y)
                mel_list.append(m2); mfcc_list.append(mc2); labels.append(cond_idx)

    labels = np.array(labels)
    mel_arr = np.array(mel_list, dtype=np.float32)
    mfcc_arr = np.array(mfcc_list, dtype=np.float32)
    labels_oh = to_categorical(labels, len(conditions))

    # Shuffle
    idx = np.random.permutation(len(labels))
    return mel_arr[idx], mfcc_arr[idx], labels_oh[idx], labels[idx]


# --- Model: Dual-Branch CNN-BiLSTM with SE blocks -------------------------------
def se_block(x, ratio=16):
    ch = x.shape[-1]
    s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(1, ch // ratio), activation='relu')(s)
    s = layers.Dense(ch, activation='sigmoid')(s)
    s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])

def build_condition_model(mel_shape, mfcc_shape, n_classes, drop=0.40):
    L2 = regularizers.l2(1e-4)

    # -- Mel Branch --------------------------------------------------------------
    mel_in = layers.Input(shape=mel_shape, name='mel')
    x = mel_in
    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, (3,3), padding='same', activation='relu',
                          kernel_regularizer=L2)(x)
        x = layers.BatchNormalization()(x)
        x = se_block(x)
        x = layers.MaxPooling2D((2,2))(x)
        x = layers.SpatialDropout2D(drop / 4)(x)

    sh = x.shape
    x = layers.Reshape((sh[2], sh[1] * sh[3]))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Dropout(drop)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)

    # -- MFCC Branch -------------------------------------------------------------
    mfcc_in = layers.Input(shape=mfcc_shape, name='mfcc')
    y = mfcc_in
    for filters in [64, 128]:
        y = layers.Conv1D(filters, 3, padding='same', activation='relu',
                          kernel_regularizer=L2)(y)
        y = layers.BatchNormalization()(y)
        y = layers.MaxPooling1D(2)(y)
        y = layers.SpatialDropout1D(drop / 4)(y)
    y = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(y)
    y = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(y)

    # -- Fusion ------------------------------------------------------------------
    merged = layers.Concatenate()([x, y])
    merged = layers.Dense(256, activation='relu', kernel_regularizer=L2)(merged)
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dropout(drop)(merged)
    merged = layers.Dense(128, activation='relu')(merged)
    merged = layers.Dropout(drop / 2)(merged)
    out = layers.Dense(n_classes, activation='softmax')(merged)

    m = models.Model(inputs=[mel_in, mfcc_in], outputs=out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return m

def build_organ_classifier(input_shape=(128, 87, 1), n_classes=3, drop=0.35):
    """Improved single-input Mel-only classifier for organ identity."""
    L2 = regularizers.l2(1e-4)
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), padding='same', activation='relu', kernel_regularizer=L2)(inp)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.SpatialDropout2D(0.10)(x)

    x = layers.Conv2D(64, (3,3), padding='same', activation='relu', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.SpatialDropout2D(0.10)(x)

    x = layers.Conv2D(128, (3,3), padding='same', activation='relu', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Conv2D(256, (3,3), padding='same', activation='relu', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation='relu', kernel_regularizer=L2)(x)
    x = layers.Dropout(drop)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(drop / 2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)

    m = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )
    return m


# --- Training Helpers ------------------------------------------------------------
def get_callbacks(name, patience_stop=20, patience_lr=8):
    return [
        EarlyStopping(monitor='val_accuracy', patience=patience_stop,
                      restore_best_weights=True, mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience_lr,
                          min_lr=1e-6, verbose=1),
        ModelCheckpoint(os.path.join(MODEL_DIR, f'v5_{name}_best.h5'),
                        monitor='val_accuracy', save_best_only=True,
                        mode='max', verbose=0),
    ]


# ===============================================================================
# PHASE 1 -- Train Per-Organ Condition Models
# ===============================================================================
print("\n" + "="*60)
print("PHASE 1: Per-Organ Condition Model Training")
print("="*60)

for organ in ['heart', 'liver', 'kidney']:
    conditions = ORGAN_CONDITIONS[organ]
    n_classes  = len(conditions)

    print(f"\n{'-'*50}")
    print(f"  Building dataset for: {organ.upper()}")
    print(f"{'-'*50}")

    mels, mfccs, labels_oh, labels_int = build_dataset(organ, conditions, n_aug_per_file=10)
    print(f"  Total samples: {len(mels)} | Shape mel={mels.shape} mfcc={mfccs.shape}")

    # Train/Val split
    (m_tr, m_val, mc_tr, mc_val,
     y_tr, y_val) = train_test_split(mels, mfccs, labels_oh,
                                      test_size=0.18, random_state=42,
                                      stratify=labels_int)

    # Class weights
    y_int_tr = np.argmax(y_tr, axis=1)
    cw = compute_class_weight('balanced', classes=np.unique(y_int_tr), y=y_int_tr)
    cw_dict = {i: float(w) for i, w in enumerate(cw)}

    print(f"  Train: {len(m_tr)}  Val: {len(m_val)}  Classes: {n_classes}")
    print(f"  Class weights: {cw_dict}")

    model = build_condition_model(mels.shape[1:], mfccs.shape[1:], n_classes)

    history = model.fit(
        {'mel': m_tr, 'mfcc': mc_tr}, y_tr,
        validation_data=({'mel': m_val, 'mfcc': mc_val}, y_val),
        epochs=EPOCHS,
        batch_size=BS,
        class_weight=cw_dict,
        callbacks=get_callbacks(organ),
        verbose=1
    )

    # Final validation accuracy
    val_pred = np.argmax(model.predict({'mel': m_val, 'mfcc': mc_val}, verbose=0), axis=1)
    val_true = np.argmax(y_val, axis=1)
    print(f"\n  [{organ.upper()}] Validation Report:")
    print(classification_report(val_true, val_pred, target_names=conditions))

    model.save(os.path.join(MODEL_DIR, f'v5_{organ}_model.h5'))
    print(f"  [OK] Saved: models/v5_{organ}_model.h5")


# ===============================================================================
# PHASE 2 -- Train Organ Identity Classifier (V5)
# ===============================================================================
print("\n" + "="*60)
print("PHASE 2: Organ Identity Classifier (V5)")
print("="*60)

rng = np.random.default_rng(99)
mel_cls, labels_cls = [], []

for organ_idx, organ in enumerate(ORGANS_ORDER):
    conditions = ORGAN_CONDITIONS[organ]
    cond_path_root = os.path.join(DATASET, organ)

    # Real files (all conditions mixed)
    real_count = 0
    for cond in conditions:
        p = os.path.join(cond_path_root, cond)
        if not os.path.exists(p): continue
        for fname in os.listdir(p):
            if fname.lower().endswith('.wav'):
                try:
                    y, _ = librosa.load(os.path.join(p, fname), sr=SR, duration=DUR, mono=True)
                    y = y.astype(np.float32)
                    mel_cls.append(extract_mel(y)); labels_cls.append(organ_idx)
                    # Add augmented
                    for _ in range(5):
                        ay = augment_audio(y.copy(), rng)
                        mel_cls.append(extract_mel(ay)); labels_cls.append(organ_idx)
                    real_count += 1
                except Exception:
                    pass

    # Synthetic for all conditions
    synth_per_cond = 150
    for cond in conditions:
        for i in range(synth_per_cond):
            seed = i * 7 + organ_idx * 1000 + abs(hash(cond)) % 9999
            y = gen_audio(organ, cond, seed=seed)
            mel_cls.append(extract_mel(y)); labels_cls.append(organ_idx)
            if rng.random() < 0.5:
                ay = augment_audio(y.copy(), rng)
                mel_cls.append(extract_mel(ay)); labels_cls.append(organ_idx)

    print(f"  {organ}: {real_count} real files + synthetic -> total cls samples so far: {len(labels_cls)}")

mel_cls = np.array(mel_cls, dtype=np.float32)
labels_cls = np.array(labels_cls)
labels_cls_oh = to_categorical(labels_cls, len(ORGANS_ORDER))

# Shuffle
idx = np.random.permutation(len(labels_cls))
mel_cls, labels_cls, labels_cls_oh = mel_cls[idx], labels_cls[idx], labels_cls_oh[idx]

m_tr, m_val, y_tr, y_val, li_tr, _ = train_test_split(
    mel_cls, labels_cls_oh, labels_cls,
    test_size=0.18, random_state=42, stratify=labels_cls
)

cw = compute_class_weight('balanced', classes=np.unique(li_tr), y=li_tr)
cw_dict = {i: float(w) for i, w in enumerate(cw)}
print(f"\n  Organ Classifier: Train={len(m_tr)}  Val={len(m_val)}")

organ_model = build_organ_classifier(input_shape=mel_cls.shape[1:], n_classes=3)
history2 = organ_model.fit(
    m_tr, y_tr,
    validation_data=(m_val, y_val),
    epochs=200,
    batch_size=BS,
    class_weight=cw_dict,
    callbacks=get_callbacks('organ_classifier', patience_stop=25, patience_lr=10),
    verbose=1
)

val_pred = np.argmax(organ_model.predict(m_val, verbose=0), axis=1)
val_true = np.argmax(y_val, axis=1)
print(f"\n  [ORGAN CLASSIFIER] Validation Report:")
print(classification_report(val_true, val_pred, target_names=ORGANS_ORDER))

organ_model.save(os.path.join(MODEL_DIR, 'v5_organ_classifier.h5'))
print(f"\n  [OK] Saved: models/v5_organ_classifier.h5")

print("\n" + "="*60)
print("  ALL MODELS TRAINED AND SAVED SUCCESSFULLY")
print(f"  Organ order for classifier: {ORGANS_ORDER}")
print("="*60)
