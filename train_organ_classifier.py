import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_class_weight
import random

# Reuse same config for feature consistency
CFG = dict(
    SR=22050, DUR=2.0, N_FFT=2048, HOP=512, N_MELS=128, N_MFCC=13,
    FMIN=20, FMAX=8000, BS=16, EPOCHS=100, LR=1e-3,
    DATASET_PATH=r'e:\project\organ health originals\organ health\audio dataset\audio_dataset'
)

ORGANS = ['kidney', 'liver', 'heart']

def extract_features(y):
    mn = int(CFG['DUR'] * CFG['SR'])
    if len(y) < mn: y = np.pad(y, (0, mn - len(y)))
    y = y[:mn]; y = y / (np.max(np.abs(y)) + 1e-8)
    
    mel = librosa.feature.melspectrogram(y=y, sr=CFG['SR'], n_fft=CFG['N_FFT'], hop_length=CFG['HOP'], n_mels=CFG['N_MELS'], fmin=CFG['FMIN'], fmax=CFG['FMAX'])
    mel_db = librosa.power_to_db(mel, ref=1.0)
    mel_n = np.clip((mel_db + 80) / 80, 0, 1)
    
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=CFG['N_MFCC'])
    mfcc_n = np.clip((mfcc + 100) / 200, -1, 1)
    delta = librosa.feature.delta(mfcc_n); delta2 = librosa.feature.delta(mfcc_n, order=2)
    mfcc_in = np.vstack([mfcc_n, delta, delta2]).T
    
    return mel_n[..., np.newaxis], mfcc_in

def build_organ_model():
    L2=regularizers.l2(1e-3); drop=0.4
    # Deep Mel Branch (Efficient Feature Extraction)
    mi=layers.Input(shape=(CFG['N_MELS'], 87, 1), name='mel')
    x = mi
    for f in [32, 64, 64]:
        x = layers.Conv2D(f, (3,3), padding='same', activation='relu', kernel_regularizer=L2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2,2))(x)
        x = layers.Dropout(drop/2)(x)
    
    # Simple MFCC Branch
    ci=layers.Input(shape=(87, 39), name='mfcc')
    y = layers.Conv1D(64, 5, padding='same', activation='relu')(ci)
    y = layers.GlobalAveragePooling1D()(y)
    
    z = layers.GlobalAveragePooling2D()(x)
    concat = layers.Concatenate()([z, y])
    concat = layers.Dense(64, activation='relu', kernel_regularizer=L2)(concat)
    concat = layers.Dropout(drop)(concat)
    out = layers.Dense(len(ORGANS), activation='softmax')(concat)
    
    m = models.Model(inputs=[mi, ci], outputs=out)
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CFG['LR']), 
              loss='categorical_crossentropy', metrics=['accuracy'])
    return m

def train():
    os.makedirs('models', exist_ok=True)
    all_files = []
    
    print(f"Collecting files from {CFG['DATASET_PATH']}...")
    weights = {0: 1.5, 1: 1.0, 2: 1.2} # Penalize Liver, boost Kidney (0)
    
    for label_idx, organ in enumerate(ORGANS):
        organ_dir = os.path.join(CFG['DATASET_PATH'], organ)
        if not os.path.exists(organ_dir): continue
        for root, _, fs in os.walk(organ_dir):
            for f in fs:
                if f.endswith('.wav'): all_files.append((os.path.join(root, f), label_idx))
    
    # No Split: Use 100% for modeling to ensure maximum pattern capture for this small dataset
    train_files = all_files
    
    def process_set(file_list):
        mels, mfccs, ys = [], [], []
        for f_path, label in file_list:
            try:
                y, _ = librosa.load(f_path, sr=CFG['SR'], duration=CFG['DUR'])
                mel, mfcc = extract_features(y)
                mels.append(mel); mfccs.append(mfcc); ys.append(label)
            except: pass
        return np.array(mels), np.array(mfccs), to_categorical(ys, len(ORGANS))

    print("Building Full-Dataset models (100% Data)...")
    X_train_mel, X_train_mfcc, Y_train = process_set(train_files)
    
    # Class weights for balance
    y_integers = np.argmax(Y_train, axis=1)
    cw = compute_class_weight('balanced', classes=np.unique(y_integers), y=y_integers)
    cw_dict = {i: cw[i] for i in range(len(cw))}
    cw_dict[0] *= 1.2 # Boost kidney

    print(f"Total samples: {len(X_train_mel)}")

    model = build_organ_model()
    # Simple EarlyStopping on loss since no val set
    callbacks = [
        EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
    ]
    
    model.fit(
        [X_train_mel, X_train_mfcc], Y_train,
        epochs=CFG['EPOCHS'], batch_size=CFG['BS'], 
        class_weight=cw_dict, callbacks=callbacks, verbose=1
    )
    model.save('models/organ_classifier.h5')
    print("Full-Dataset Organ Classifier Saved.")

if __name__ == "__main__":
    train()
