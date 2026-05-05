import os
import numpy as np
import soundfile as sf
from train import gen_audio, ORGAN_CONDITIONS

def generate_demo():
    os.makedirs('demo_samples', exist_ok=True)
    
    demos = [
        ('heart', 'normal'),
        ('liver', 'cirrhosis'),
        ('kidney', 'cyst')
    ]
    
    for organ, cond in demos:
        filename = f"demo_samples/test_{organ}_{cond}.wav"
        print(f"Generating demo for {organ} ({cond}) -> {filename}")
        
        # Use a consistent seed for demos
        audio, sr = gen_audio(organ, cond, seed=999)
        
        sf.write(filename, audio, sr)
        print(f"Saved {filename}")

if __name__ == "__main__":
    generate_demo()
