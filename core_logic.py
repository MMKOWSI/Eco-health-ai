import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import scipy.ndimage
import matplotlib.pyplot as plt
import io
from PIL import Image

# Global Configuration
CFG = dict(
    SR=22050, 
    DUR=2.0, 
    N_FFT=2048, 
    HOP=512, 
    N_MELS=128, 
    N_MFCC=13,
    FMIN=20, 
    FMAX=8000, 
    BS=64, 
    EPOCHS=15, 
    FOLDS=3,
    DROP=0.35, 
    LR=1e-3, 
    N=150, 
    AUG=3
)

ORGAN_CONDITIONS = {
    'heart' : ['normal','stenosis','regurgitation','arrhythmia'],
    'liver' : ['normal','fibrosis','cirrhosis','steatosis'],
    'kidney': ['normal','stenosis','cyst','hydronephrosis'],
}

SEVERITY_MAP = {
    'normal':'Normal','stenosis':'Moderate','regurgitation':'Moderate',
    'arrhythmia':'Severe','fibrosis':'Mild','cirrhosis':'Severe',
    'steatosis':'Mild','cyst':'Mild','hydronephrosis':'Moderate',
}

COND_DISPLAY = {
    'normal':'Normal','stenosis':'Stenosis','regurgitation':'Regurgitation',
    'arrhythmia':'Arrhythmia','fibrosis':'Fibrosis','cirrhosis':'Cirrhosis',
    'steatosis':'Steatosis','cyst':'Cyst','hydronephrosis':'Hydronephrosis',
}

# --- Audio Utilities ---

def load_audio_safe(src):
    """Universal audio loader handling files, arrays, and tuples."""
    sr_t = int(CFG['SR'])
    if isinstance(src, tuple):
        sr_raw, y = src[0], src[1]
        y = np.array(y, dtype=np.float32)
        if y.ndim > 1: y = y.mean(axis=1)
        if int(sr_raw) != sr_t:
            y = librosa.resample(y, orig_sr=int(sr_raw), target_sr=sr_t)
        return y, sr_t
    if isinstance(src, np.ndarray):
        y = np.array(src, dtype=np.float32)
        if y.ndim > 1: y = y.mean(axis=1)
        return y, sr_t
    path = str(src).strip()
    y, sr = librosa.load(path, sr=sr_t, mono=True)
    return y.astype(np.float32), sr_t

def extract_features(audio_input):
    """V3 Pipeline: Per-Sample MinMax Normalization for Spectral Texture."""
    if isinstance(audio_input, np.ndarray):
        y, sr = audio_input.astype(np.float32), int(CFG['SR'])
    else:
        y, sr = load_audio_safe(audio_input)

    mn = int(CFG['DUR'] * CFG['SR'])
    if sr != CFG['SR']:
        y = librosa.resample(y, orig_sr=sr, target_sr=CFG['SR'])
    if len(y) < mn:
        y = np.pad(y, (0, mn-len(y)), mode='reflect')
    y = y[:mn]
    y = y / (np.max(np.abs(y)) + 1e-8)

    # 1. Mel-spectrogram with per-sample normalization (V3 matching: no fmin/fmax to align with training)
    mel = librosa.feature.melspectrogram(y=y, sr=CFG['SR'],
                 n_fft=CFG['N_FFT'], hop_length=CFG['HOP'],
                 n_mels=CFG['N_MELS'])
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Per-sample MinMax scaling to [0, 1]
    _min, _max = mel_db.min(), mel_db.max()
    mel_n = (mel_db - _min) / (_max - _min + 1e-8)
    mel_in = mel_n[..., np.newaxis]

    # 2. Simplified features (Matching V3 training which dropped complex MFCC logic)
    # Note: app.py still uses mfcc_in for diagnostic plots, so we keep a basic version
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=CFG['N_MFCC'])
    mfcc_n = np.clip((mfcc + 100) / 200, -1, 1)
    delta = librosa.feature.delta(mfcc_n); delta2 = librosa.feature.delta(mfcc_n, order=2)
    mfcc_in = np.vstack([mfcc_n, delta, delta2]).T

    avg_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=CFG['SR'])[0])

    return mel_in, mfcc_in, mel_db, avg_centroid

# --- Augmentation ---

def augment(y, sr, atype, seed=0):
    rng=np.random.default_rng(seed); y=y.copy()
    mn=int(CFG['DUR']*sr)
    if atype==0:
        y=librosa.effects.time_stretch(y,rate=float(rng.uniform(0.83,1.17)))
    elif atype==1:
        snr=float(rng.uniform(16,36)); pw=float(np.mean(y**2))
        y=y+np.sqrt(pw/(10**(snr/10)))*rng.standard_normal(len(y)).astype(np.float32)
    elif atype==2:
        y=y*float(rng.uniform(0.70,1.30))
    elif atype==3:
        ml=int(rng.uniform(0.04,0.14)*len(y))
        ms=int(rng.integers(0,max(1,len(y)-ml)))
        y[ms:ms+ml]=0
    elif atype==4:
        y=librosa.effects.pitch_shift(y,sr=sr,n_steps=float(rng.uniform(-2.5,2.5)))
    if len(y)<mn: y=np.pad(y,(0,mn-len(y)),mode='reflect')
    y=y[:mn]
    return librosa.util.normalize(y).astype(np.float32)

def spec_augment(mel, seed=0):
    rng = np.random.default_rng(seed); mel = mel.copy()
    f_mask_max, t_mask_max = 16, 12
    # Freq mask
    f = int(rng.integers(0, f_mask_max))
    f0 = int(rng.integers(0, mel.shape[0] - f))
    mel[f0 : f0 + f, :] = 0
    # Time mask
    t = int(rng.integers(0, t_mask_max))
    t0 = int(rng.integers(0, mel.shape[1] - t))
    mel[:, t0 : t0 + t] = 0
    return mel
    
# --- Test-Time Augmentation (TTA) ---

def tta_predict(model, y, sr, n_passes=5):
    """Accurate inference using dictionary inputs and TTA passes."""
    all_probs = []
    
    # 1. Base inference
    m1, mc1 = extract_features(y)[:2]
    # Standard list input for Keras functional compatibility
    all_probs.append(model.predict([m1[np.newaxis,...], mc1[np.newaxis,...]], verbose=0))
    
    # 2. Augmented passes
    for i in range(n_passes - 1):
        aug_y = augment(y, sr, atype=i % 3, seed=i+42) 
        m, mc = extract_features(aug_y)[:2]
        all_probs.append(model.predict([m[np.newaxis,...], mc[np.newaxis,...]], verbose=0))
    
    avg_probs = np.mean(all_probs, axis=0)[0]
    return avg_probs

# --- Model Architecture ---

def se_block(input_tensor, ratio=16):
    channels = input_tensor.shape[-1]
    se = layers.GlobalAveragePooling2D()(input_tensor)
    se = layers.Dense(channels // ratio, activation='relu')(se)
    se = layers.Dense(channels, activation='sigmoid')(se)
    se = layers.Reshape((1, 1, channels))(se)
    return layers.Multiply()([input_tensor, se])

def build_model(ms, mcs, nc, drop=0.35):
    L2=regularizers.l2(1e-4)
    # Branch 1: Mel
    mi=layers.Input(shape=ms,name='mel'); x1=mi
    for f in [32,64,128]:
        x1=layers.Conv2D(f,(3,3),activation='relu',padding='same',kernel_regularizer=L2)(x1)
        x1=layers.BatchNormalization()(x1)
        x1=se_block(x1)
        x1=layers.MaxPooling2D((2,2))(x1)
        x1=layers.SpatialDropout2D(drop/4)(x1)
    
    sh=x1.shape; x1=layers.Reshape((sh[2],sh[1]*sh[3]))(x1)
    x1=layers.Bidirectional(layers.LSTM(128,return_sequences=True))(x1)
    x1=layers.Dropout(drop)(x1)
    x1=layers.Bidirectional(layers.LSTM(64,return_sequences=False))(x1)

    # Branch 2: MFCC
    ci = layers.Input(shape=mcs, name='mfcc'); x2 = ci
    for f in [64, 128]:
        x2 = layers.Conv1D(f, 3, activation='relu', padding='same', kernel_regularizer=L2)(x2)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.MaxPooling1D(2)(x2)
        x2 = layers.SpatialDropout1D(drop/4)(x2)
        
    x2 = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x2)
    x2 = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(x2)

    # Fusion Mode
    x = layers.Concatenate()([x1, x2])
    x = layers.Dense(256, activation='relu', kernel_regularizer=L2)(x)
    x = layers.BatchNormalization()(x); x = layers.Dropout(drop)(x)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(nc, activation='softmax')(x)
    
    # Use AdamW for better stability vs Adam
    m = models.Model(inputs=[mi, ci], outputs=out)
    m.compile(optimizer=tf.keras.optimizers.Adam(CFG['LR']),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return m

def detect_organ(model, audio, sr=22050):
    """
    Hybrid identity check: Combines AI model and high-level spectral physics
    to allow the API to implementation Consensus-Based Validation.
    """
    m_in, mc_in, _, _ = extract_features(audio)
    
    # 1. AI Inference (V3 Model: Mel-only input)
    probs = model.predict(m_in[np.newaxis,...], verbose=0)[0]
    ai_idx = np.argmax(probs)
    
    # Consistent V3 mapping: 0: heart, 1: liver, 2: kidney
    organs = ['heart', 'liver', 'kidney']
    ai_organ = organs[ai_idx]
    
    # Physics-based spectral check (Dominant Frequency)
    y, _ = load_audio_safe(audio)
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    
    # Skip subsonic noise below 100Hz
    min_bin = np.searchsorted(freqs, 100)
    avg_spec = np.mean(S[min_bin:], axis=1)
    peak_idx = np.argmax(avg_spec) + min_bin
    peak_freq = float(freqs[peak_idx])
    
    # 2. Physics Check (Spectral Dominance)
    phys_organ = 'liver' # Default
    if peak_freq < 200:
        phys_organ = 'heart'
    elif 200 <= peak_freq < 2000:
        phys_organ = 'kidney'
        
    avg_probs = [float(p) for p in probs]
    return ai_organ, phys_organ, avg_probs, peak_freq

# --- Visual Diagnostics ---

def get_grad_cam_heatmap(model, mel_in, mfcc_in, class_idx, last_conv_layer_name='conv2d_2'):
    """
    Real Grad-CAM implementation. 
    Notes: We target the mel-spectrogram branch (Conv2D).
    """
    # 1. Create a model that outputs the last conv layer and the predictions
    try:
        grad_model = models.Model(
            [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
        )
    except ValueError:
        # Fallback if layer names are different (e.g. model saved differently)
        conv_layers = [l.name for l in model.layers if 'conv2d' in l.name.lower()]
        last_conv = conv_layers[-1] if conv_layers else last_conv_layer_name
        grad_model = models.Model(
            [model.inputs], [model.get_layer(last_conv).output, model.output]
        )

    # 2. Gradient Tape
    with tf.GradientTape() as tape:
        # Pass as list [mel, mfcc]
        conv_outputs, predictions = grad_model([mel_in, mfcc_in])
        loss = predictions[:, class_idx]

    # 3. Gradients of the class output w.r.t the conv output
    grads = tape.gradient(loss, conv_outputs)
    
    # 4. Global Average Pooling of Gradients (Weights)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 5. Weighted combination of conv outputs
    cam = tf.reduce_sum(tf.multiply(weights, conv_outputs), axis=-1)
    
    # 6. ReLU and Normalization
    heatmap = np.maximum(cam[0], 0)
    heatmap /= (np.max(heatmap) + 1e-8)
    return heatmap

def generate_diagnostic_plots(mel_db, heatmap, condition_display_name, organ):
    """Generates premium diagnostic visual output aligned with clinical theme."""
    # Clinical High-Contrast Theme (Light)
    BG='#f8fafc'; CARD='#ffffff'; TEXT='#1e293b'; ACCENT='#2563eb'
    shadow_color = 'rgba(0, 0, 0, 0.1)'
    
    # Resize heatmap to match mel_db
    H, W = mel_db.shape
    heatmap_resized = scipy.ndimage.zoom(heatmap, (H/heatmap.shape[0], W/heatmap.shape[1]))
    
    # 1. Spectrogram
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    fig1.patch.set_facecolor(BG); ax1.set_facecolor(CARD)
    ax1.imshow(mel_db, aspect='auto', origin='lower', cmap='viridis')
    ax1.set_title('Spectral Analysis (Diagnostic View)', color=TEXT, fontweight='bold')
    ax1.axis('off')
    plt.tight_layout()
    buf1 = io.BytesIO(); plt.savefig(buf1, format='png', bbox_inches='tight', facecolor=BG)
    plt.close()
    
    # 2. Grad-CAM Overlay
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    fig2.patch.set_facecolor(BG); ax2.set_facecolor(CARD)
    ax2.imshow(mel_db, aspect='auto', origin='lower', cmap='gray', alpha=0.3)
    ax2.imshow(heatmap_resized, aspect='auto', origin='lower', cmap='jet', alpha=0.7)
    ax2.set_title(f'Focus Region: {condition_display_name}', color=TEXT, fontweight='bold')
    ax2.axis('off')
    plt.tight_layout()
    buf2 = io.BytesIO(); plt.savefig(buf2, format='png', bbox_inches='tight', facecolor=BG)
    plt.close()
    
    buf1.seek(0); img1 = Image.open(buf1)
    buf2.seek(0); img2 = Image.open(buf2)
    
    return img1, img2
