import numpy as np
import soundfile as sf
import sys

# Simplified generator for a test file
def generate_normal_heart_audio(duration=2.0, sr=22050):
    t = np.linspace(0, duration, int(sr*duration), endpoint=False)
    y = np.zeros(len(t))
    rng = np.random.default_rng(42)
    bpm = 65.0
    cy = 60 / bpm
    for b in np.arange(0.05, t[-1], cy):
        m = (t >= b) & (t < b + 0.11)
        y[m] += 0.95 * np.sin(2 * np.pi * 48 * t[m]) * np.exp(-28 * (t[m] - b))
    y += 0.005 * rng.standard_normal(len(t))
    
    # Normalize
    p = np.max(np.abs(y))
    y = y / (p + 1e-8) if p > 0 else y
    
    # Envelope
    a=0.025; r=0.04
    at=int(a*sr); rt=int(r*sr); e=np.ones(len(y))
    e[:at]=np.linspace(0,1,at); e[-rt:]=np.linspace(1,0,rt)
    y = y * e
    
    return y, sr

audio, sr = generate_normal_heart_audio()
sf.write("test_heart.wav", audio.astype(np.float32), sr)
print("Saved test_heart.wav")
