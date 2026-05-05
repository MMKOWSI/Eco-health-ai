import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from sklearn.utils import compute_class_weight

CFG = dict(SR=22050, DUR=2.0, N_FFT=2048, HOP=512, N_MELS=128, FMIN=20, FMAX=8000, BS=8, EPOCHS=100)
ORGANS = ['kidney', 'liver', 'heart']
DATASET_PATH = r'e:\project\organ health originals\organ health\audio dataset\audio_dataset'

def extract_features_v3(y):
    # Use Per-Sample normalization to highlight texture
    mel = librosa.feature.melspectrogram(y=y, sr=CFG['SR'], n_fft=CFG['N_FFT'], hop_length=CFG['HOP'], n_mels=CFG['N_MELS'])
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Scale to [0, 1] based on per-sample min/max
    mn, mx = mel_db.min(), mel_db.max()
    mel_n = (mel_db - mn) / (mx - mn + 1e-8)
    return mel_n[..., np.newaxis]

def build_simple_cnn():
    mi = layers.Input(shape=(128, 87, 1))
    x = layers.Conv2D(16, (3,3), activation='relu', padding='same')(mi)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(3, activation='softmax')(x)
    m = models.Model(mi, out)
    m.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return m

all_files = []
for idx, organ in enumerate(ORGANS):
    organ_dir = os.path.join(DATASET_PATH, organ)
    for root, _, fs in os.walk(organ_dir):
        for f in fs:
            if f.endswith('.wav'): all_files.append((os.path.join(root, f), idx))

X, Y = [], []
for f_path, label in all_files:
    y, _ = librosa.load(f_path, sr=CFG['SR'], duration=CFG['DUR'])
    if len(y) < CFG['SR']*2: y = np.pad(y, (0, int(CFG['SR']*2)-len(y)))
    X.append(extract_features_v3(y[:int(CFG['SR']*2)]))
    Y.append(label)

X = np.array(X)
Y = to_categorical(Y, 3)

# Shuffle properly
idx = np.arange(len(X))
np.random.shuffle(idx)
X, Y = X[idx], Y[idx]

model = build_simple_cnn()
model.fit(X, Y, epochs=CFG['EPOCHS'], batch_size=CFG['BS'], verbose=1)
model.save('models/organ_classifier.h5')
print("V3 Model Saved.")
