"""
train_v4.py - Improved Organ Classifier with Augmentation and Balanced Class Weights.
Uses fixed organ order: 0=heart, 1=liver, 2=kidney (to match core_logic.py)
"""
import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils import compute_class_weight

# ─── Config ────────────────────────────────────────────────────────────────────
SR = 22050
DUR = 2.0
N_MELS = 128
N_FFT = 2048
HOP = 512

# Fixed order MUST match core_logic.py detect_organ organs list
ORGANS = ['heart', 'liver', 'kidney']
DATASET_PATH = r'e:\project\organ health originals\organ health\audio dataset\audio_dataset'
MODEL_OUT = r'e:\project\organ health originals\organ health\models\organ_classifier.h5'

# ─── Feature Extraction ─────────────────────────────────────────────────────────
def extract(y, sr=SR):
    mn = int(DUR * sr)
    if len(y) < mn:
        y = np.pad(y, (0, mn - len(y)), mode='reflect')
    y = y[:mn]
    y = y / (np.max(np.abs(y)) + 1e-8)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mn_, mx_ = mel_db.min(), mel_db.max()
    mel_n = (mel_db - mn_) / (mx_ - mn_ + 1e-8)
    return mel_n[..., np.newaxis]

def augment(y, sr=SR):
    """Simple augmentation: time stretch + noise + pitch shift."""
    rng = np.random.default_rng()
    choice = rng.integers(0, 3)
    if choice == 0:
        rate = float(rng.uniform(0.85, 1.15))
        y = librosa.effects.time_stretch(y, rate=rate)
    elif choice == 1:
        noise = rng.normal(0, 0.005, len(y)).astype(np.float32)
        y = y + noise
    else:
        n_steps = float(rng.uniform(-2, 2))
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    return y.astype(np.float32)

# ─── Build Dataset ──────────────────────────────────────────────────────────────
all_files = []
for label_idx, organ in enumerate(ORGANS):
    organ_dir = os.path.join(DATASET_PATH, organ)
    for root, _, fs in os.walk(organ_dir):
        for f in fs:
            if f.endswith('.wav'):
                all_files.append((os.path.join(root, f), label_idx))

print(f"Total files: {len(all_files)}")

X, Y = [], []
for f_path, label in all_files:
    try:
        y, _ = librosa.load(f_path, sr=SR, duration=DUR, mono=True)
        y = y.astype(np.float32)
        X.append(extract(y))
        Y.append(label)
        # Augment x2 per sample for richer training
        for _ in range(2):
            aug_y = augment(y.copy())
            X.append(extract(aug_y))
            Y.append(label)
    except Exception as e:
        print(f"  Skipping {f_path}: {e}")

X = np.array(X, dtype=np.float32)
Y_cat = to_categorical(Y, len(ORGANS))
print(f"Dataset shape: X={X.shape}, Y={Y_cat.shape}")

# Shuffle
idx = np.arange(len(X))
np.random.shuffle(idx)
X, Y_cat = X[idx], Y_cat[idx]

# Class weights
cw = compute_class_weight('balanced', classes=np.unique(Y), y=np.array(Y)[idx])
cw_dict = {i: cw[i] for i in range(len(cw))}
print(f"Class weights: {cw_dict}")

# ─── Model ──────────────────────────────────────────────────────────────────────
def build_model(input_shape=(128, 87, 1)):
    L2 = regularizers.l2(1e-4)
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), activation='relu', padding='same', kernel_regularizer=L2)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.SpatialDropout2D(0.1)(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.SpatialDropout2D(0.1)(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu', kernel_regularizer=L2)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(len(ORGANS), activation='softmax')(x)

    m = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )
    return m

# ─── Train ──────────────────────────────────────────────────────────────────────
model = build_model(X.shape[1:])
model.summary()

callbacks = [
    EarlyStopping(monitor='loss', patience=12, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, verbose=1, min_lr=1e-5)
]

model.fit(
    X, Y_cat,
    epochs=150,
    batch_size=16,
    class_weight=cw_dict,
    callbacks=callbacks,
    verbose=1
)

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
model.save(MODEL_OUT)
print(f"\nV4 Model saved -> {MODEL_OUT}")
print(f"Organ order: {ORGANS} (0=heart, 1=liver, 2=kidney)")
