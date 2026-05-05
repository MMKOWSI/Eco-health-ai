import os, time, warnings
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Centralized Core Logic
from core_logic import (
    CFG, ORGAN_CONDITIONS, 
    load_audio_safe, extract_features, 
    augment, spec_augment, build_model
)

# AUDIO GENERATORS (Preserved for synthetic training data production)
def _norm(y): p=np.max(np.abs(y)); return y/(p+1e-8) if p>0 else y
def _env(y,sr,a=0.025,r=0.04):
    at=int(a*sr); rt=int(r*sr); e=np.ones(len(y))
    e[:at]=np.linspace(0,1,at); e[-rt:]=np.linspace(1,0,rt)
    return y*e

# Heart Generators
def _hn(t,sr,rng):            
    bpm=rng.uniform(60,72); cy=60/bpm; y=np.zeros(len(t))
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.11)
        y[m]+=0.95*np.sin(2*np.pi*48*t[m])*np.exp(-28*(t[m]-b))
        y[m]+=0.70*np.sin(2*np.pi*82*t[m])*np.exp(-32*(t[m]-b))
        y[m]+=0.40*np.sin(2*np.pi*130*t[m])*np.exp(-38*(t[m]-b))
        m2=(t>=b+0.11)&(t<b+0.31)
        y[m2]+=0.03*np.sin(2*np.pi*70*t[m2])*np.exp(-5*(t[m2]-b-0.11))
        b2=b+0.33; m3=(t>=b2)&(t<b2+0.08)
        y[m3]+=0.75*np.sin(2*np.pi*95*t[m3])*np.exp(-45*(t[m3]-b2))
        y[m3]+=0.42*np.sin(2*np.pi*138*t[m3])*np.exp(-48*(t[m3]-b2))
    y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _hs(t,sr,rng):            
    bpm=rng.uniform(82,102); cy=60/bpm; y=np.zeros(len(t))
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.08)
        y[m]+=0.50*np.sin(2*np.pi*80*t[m])*np.exp(-40*(t[m]-b))
        m2=(t>=b+0.08)&(t<b+0.36)
        e2=np.sin(np.pi*(t[m2]-b-0.08)/0.28)
        y[m2]+=1.0*e2*np.sin(2*np.pi*450*t[m2])
        y[m2]+=0.85*e2*rng.standard_normal(np.sum(m2))
        y[m2]+=0.65*e2*np.sin(2*np.pi*700*t[m2])
        y[m2]+=0.42*e2*np.sin(2*np.pi*900*t[m2])
    y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _hr(t,sr,rng):            
    bpm=rng.uniform(72,90); cy=60/bpm; y=np.zeros(len(t))
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.07)
        # Heart Ultra-Low Band: 40-150 Hz
        y[m]+=0.38*np.sin(2*np.pi*rng.uniform(40,70)*t[m])*np.exp(-36*(t[m]-b))
        m2=(t>=b+0.07)&(t<b+0.40)
        y[m2]+=0.95*np.sin(2*np.pi*rng.uniform(80,110)*t[m2])
        y[m2]+=0.72*np.sin(2*np.pi*rng.uniform(120,150)*t[m2])
        m3=(t>=b+0.40)&(t<b+0.54)
        y[m3]-=0.62*np.sin(2*np.pi*178*t[m3])*np.exp(-18*(t[m3]-b-0.40))
    y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _ha(t,sr,rng):            
    y=np.zeros(len(t)); b=0.05
    while b<t[-1]:
        rr=rng.uniform(0.32,1.25)
        if b+0.08<t[-1]:
            m=(t>=b)&(t<b+0.08); amp=rng.uniform(0.28,1.0)
            # Heart Ultra-Low Band
            y[m]+=amp*np.sin(2*np.pi*rng.uniform(40,60)*t[m])*np.exp(-36*(t[m]-b))
            y[m]+=amp*0.38*np.sin(2*np.pi*rng.uniform(100,140)*t[m])*np.exp(-40*(t[m]-b))
            if rng.random()<0.42 and b+0.26<t[-1]:
                pvc=b+rng.uniform(0.18,0.28); mp=(t>=pvc)&(t<pvc+0.07)
                y[mp]+=0.28*np.sin(2*np.pi*82*t[mp])*np.exp(-48*(t[mp]-pvc))
        b+=rr
    y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

# Liver Generators
def _ln(t,sr,rng):            
    # Liver Mid Band Drone: 400-800 Hz
    y =0.88*np.sin(2*np.pi*400*t); y+=0.50*np.sin(2*np.pi*600*t+0.35); y+=0.30*np.sin(2*np.pi*800*t+0.70)
    y+=0.08*np.sin(2*np.pi*500*t); y+=0.05*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _lf(t,sr,rng):            
    y =0.45*np.sin(2*np.pi*2.5*t); y+=0.08*np.sin(2*np.pi*5.8*t+0.3); y+=0.22*np.sin(2*np.pi*0.9*t)
    y+=0.0001*rng.standard_normal(len(t))*np.exp(-1.0*t); y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _lc(t,sr,rng):            
    y =-0.82*np.sin(2*np.pi*2.5*t); y+=0.40*np.sin(2*np.pi*1.4*t+1.1); y+=0.58*rng.standard_normal(len(t))*0.30
    for f in [7,14,22,32]: y+=0.22*np.sin(2*np.pi*f*t+rng.uniform(0,6.28))
    y+=0.28*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _lst(t,sr,rng):           
    # Liver Mid Band
    y =0.35*np.sin(2*np.pi*450*t); y+=0.18*np.sin(2*np.pi*650*t+0.4)
    y+=0.38*np.sin(2*np.pi*850*t)*rng.standard_normal(len(t))*0.26; y+=0.15*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

# Kidney Generators
def _kn(t,sr,rng):            
    # Kidney Normal: Faster cadence (95-105 BPM) and much higher frequencies (1200, 2200 Hz)
    bpm=rng.uniform(95,105); cy=60/bpm; y=np.zeros(len(t))
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.08) # Shorter duration pulses
        # Kidney High Band: 3000-7000 Hz
        y[m]+=0.85*np.sin(2*np.pi*rng.uniform(3000,3500)*t[m])*np.exp(-35*(t[m]-b))
        y[m]+=0.55*np.sin(2*np.pi*rng.uniform(6000,7000)*t[m])*np.exp(-40*(t[m]-b))
        m2=(t>=b+0.08)&(t<b+cy*0.8)
        if np.sum(m2)>0:
            dt=t[m2]-b-0.08
            y[m2]+=0.3*np.exp(-3.0*dt)
    y+=0.015*rng.standard_normal(len(t))
    return _norm(_env(y,sr)) * 0.8 # Standardizing amplitude

def _ks(t,sr,rng):            
    # Kidney Stenosis: High frequency whistling/bruit (1800, 3200 Hz)
    bpm=rng.uniform(90,110); cy=60/bpm; y=np.zeros(len(t))
    # Kidney High Band Stenosis: 4000-7500 Hz
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.22); rs=t[m]-b
        y[m]+=0.92*np.sin(np.pi*rs/0.22)*np.sin(2*np.pi*4000*t[m])
        y[m]+=0.55*np.sin(2*np.pi*7500*t[m])*np.exp(-15*rs)
    y+=0.028*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _kc(t,sr,rng):            
    y =0.08*np.sin(2*np.pi*1.8*t); y+=0.05*np.sin(2*np.pi*3.5*t+0.5)
    for wt in rng.uniform(0.2,1.8,5):
        m=(t>=wt)&(t<wt+0.04)
        # Shifted frequency for Kidney Cyst: 120Hz
        # Kidney High Band Cyst: 5000 Hz
        y[m]+=0.18*np.sin(2*np.pi*5000*t[m])*np.exp(-24*(t[m]-wt))
    y+=0.0001*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def _kh(t,sr,rng):            
    bpm=rng.uniform(64,80); cy=60/bpm; y=np.zeros(len(t))
    for b in np.arange(0.05,t[-1],cy):
        m=(t>=b)&(t<b+0.12)
        # Shifted frequency for Kidney Hydronephrosis: 320Hz
        y[m]+=1.0*np.sin(2*np.pi*320*t[m])*np.exp(-35*(t[m]-b))
        y[m]+=0.58*np.sin(2*np.pi*172*t[m])*np.exp(-38*(t[m]-b))
        nt=b+0.14; mn=(t>=nt)&(t<nt+0.08)
        y[mn]-=0.52*np.exp(-24*(t[mn]-nt))
        m2=(t>=b+0.22)&(t<b+cy*0.85)
        if np.sum(m2)>0: y[m2]+=0.04*np.sin(2*np.pi*34*t[m2])
    y+=0.010*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

GEN = {
    'heart' :{'normal':_hn,'stenosis':_hs,'regurgitation':_hr,'arrhythmia':_ha},
    'liver' :{'normal':_ln,'fibrosis':_lf,'cirrhosis':_lc,'steatosis':_lst},
    'kidney':{'normal':_kn,'stenosis':_ks,'cyst':_kc,'hydronephrosis':_kh},
}

def gen_audio(organ, cond, seed=42):
    sr=CFG['SR']; t=np.linspace(0,CFG['DUR'],int(sr*CFG['DUR']),endpoint=False)
    rng=np.random.default_rng(seed)
    return GEN[organ][cond](t,sr,rng).astype(np.float32), sr


if __name__ == "__main__":
    DATASET_PATH = os.path.join("audio dataset", "audio_dataset")
    print(f"Loading Dataset from: {DATASET_PATH}...")
    
    rng = np.random.default_rng(42)
def save_training_reports(history, model, data, organ, conditions):
    """Generates and saves performance charts and confusion matrices."""
    os.makedirs('reports', exist_ok=True)
    
    # 1. Training History Plot
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Accuracy', color='#00d4ff', lw=2)
    plt.title(f'{organ.capitalize()} - Accuracy')
    plt.grid(True, alpha=0.3); plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Loss', color='#ff5252', lw=2)
    plt.title(f'{organ.capitalize()} - Loss')
    plt.grid(True, alpha=0.3); plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'reports/{organ}_history.png')
    plt.close()

    # 2. Confusion Matrix
    y_true = data['labels_int']
    y_pred_raw = model.predict([data['mel'], data['mfcc']], verbose=0)
    y_pred = np.argmax(y_pred_raw, axis=1)
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=conditions, yticklabels=conditions)
    plt.title(f'{organ.capitalize()} - Confusion Matrix')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'reports/{organ}_conf_matrix.png')
    plt.close()
    
    print(f"  [REPORT] Saved history and confusion matrix to reports/{organ}_*")

if __name__ == "__main__":
    DATASET_PATH = os.path.join("audio dataset", "audio_dataset")
    print(f"Loading Dataset from: {DATASET_PATH}...")
    
    rng = np.random.default_rng(42)
    ALL_DATA = {}
    for organ, conditions in ORGAN_CONDITIONS.items():
        mel_list, mfcc_list, labels = [], [], []
        organ_path = os.path.join(DATASET_PATH, organ)
        
        for cond in conditions:
            cond_path = os.path.join(organ_path, cond)
            if not os.path.exists(cond_path):
                print(f"  [WARNING] Folder missing for {organ}/{cond}. Using synthetic fallback.")
                for i in range(CFG['N']):
                    seed = i + abs(hash(organ+cond)) % 88888
                    audio, sr = gen_audio(organ, cond, seed=seed)
                    m_in, mc_in = extract_features(audio)[:2]
                    mel_list.append(m_in); mfcc_list.append(mc_in); labels.append(cond)
                continue

            wav_files = [f for f in os.listdir(cond_path) if f.lower().endswith('.wav')]
            print(f"  Processing {organ}/{cond}: {len(wav_files)} files found.")
            
            for fname in wav_files:
                fpath = os.path.join(cond_path, fname)
                try:
                    audio, sr = load_audio_safe(fpath)
                    m_in, mc_in = extract_features(audio)[:2]
                    # Clinical importance: Repeat real folder data to increase weighting
                    for _ in range(2): 
                        mel_list.append(m_in); mfcc_list.append(mc_in); labels.append(cond)
                    
                    n_aug = max(1, (CFG['N'] // max(1, len(wav_files))) - 1)
                    for i in range(n_aug):
                        seed = i + abs(hash(fname)) % 9999
                        aug = augment(audio, sr, atype=i % 5, seed=seed)
                        m2, mc2 = extract_features(aug)[:2]
                        if rng.random() < 0.5:
                            m2 = spec_augment(m2.squeeze(), seed=seed).reshape(m2.shape)
                        mel_list.append(m2); mfcc_list.append(mc2); labels.append(cond)
                except Exception as e:
                    print(f"    [SKIP] Error loading {fname}: {e}")

        li = [conditions.index(l) for l in labels]
        lo = to_categorical(li, len(conditions))
        ALL_DATA[organ] = dict(
            mel=np.array(mel_list,dtype=np.float32),
            mfcc=np.array(mfcc_list,dtype=np.float32),
            labels_oh=lo, labels_int=li)

    from sklearn.utils import shuffle
    for organ in ['heart','liver','kidney']:
        d=ALL_DATA[organ]
        nc=len(ORGAN_CONDITIONS[organ])
        cw=compute_class_weight('balanced',classes=np.unique(d['labels_int']),y=d['labels_int'])
        cwd={i:float(w) for i,w in enumerate(cw)}
        
        # Explicit shuffle data BEFORE passing to Keras to stabilize BatchNormalization
        mels_s, mfccs_s, y_s = shuffle(d['mel'], d['mfcc'], d['labels_oh'], random_state=42)

        print(f"Training {organ}...")
        model = build_model(d['mel'].shape[1:], d['mfcc'].shape[1:], nc, CFG['DROP'])
        
        cbs=[
            tf.keras.callbacks.EarlyStopping(monitor='accuracy', patience=8, restore_best_weights=True, mode='max'),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=4, min_lr=1e-6),
        ]

        history = model.fit(
            {'mel': mels_s, 'mfcc': mfccs_s}, 
            y_s,
            epochs=CFG['EPOCHS'], 
            batch_size=CFG['BS'],
            class_weight=cwd, 
            callbacks=cbs, 
            verbose=1)
        
        model.save(f'models/{organ}_model.h5')
        save_training_reports(history, model, {'mel':mels_s, 'mfcc':mfccs_s, 'labels_int': np.argmax(y_s, axis=1)}, organ, ORGAN_CONDITIONS[organ])
        
    print("Training Complete. All models and reports saved.")
