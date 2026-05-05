import sys
import os
sys.path.append(os.getcwd())
from train import gen_audio, extract_features

print("Testing audio generation...")
audio, sr = gen_audio('heart', 'normal', seed=42)
print("Extracted audio shape:", audio.shape)
mel, mfcc = extract_features(audio)
print("Mel shape:", mel.shape)
print("MFCC shape:", mfcc.shape)
print("Extraction successful.")
