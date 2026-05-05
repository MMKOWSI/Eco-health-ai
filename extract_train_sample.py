import numpy as np
import soundfile as sf

def _norm(y):
    p=np.max(np.abs(y)); return y/(p+1e-8) if p>0 else y

def _env(y,sr,a=0.025,r=0.04):
    at=int(a*sr); rt=int(r*sr); e=np.ones(len(y))
    e[:at]=np.linspace(0,1,at); e[-rt:]=np.linspace(1,0,rt)
    return y*e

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
    y+=0.005*rng.standard_normal(len(t))
    return _norm(_env(y,sr))

def gen_train_audio():
    sr=22050; DUR=2.0
    t=np.linspace(0,DUR,int(sr*DUR),endpoint=False)
    # use seed exactly like training loop: 0 + abs(hash('heartnormal')) % 88888
    # Actually, we can just use any test data using the FULL generator structure
    rng=np.random.default_rng(1) 
    return _hn(t,sr,rng).astype(np.float32), sr

audio, sr = gen_train_audio()
sf.write("train_sample_heart.wav", audio, sr)
print("Saved train_sample_heart.wav")
