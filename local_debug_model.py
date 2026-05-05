import os
import numpy as np
import tensorflow as tf
import librosa
from core_logic import CFG, extract_features

ORGANS_LIST = ['heart', 'liver', 'kidney']
MODEL_PATH = 'e:/project/organ health originals/organ health/models/organ_classifier.h5'
TEST_DIR = 'e:/project/organ health originals/organ health/verified_test_data'

def test_local():
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")
    
    files = [f for f in os.listdir(TEST_DIR) if f.endswith('.wav')]
    for f in files:
        path = os.path.join(TEST_DIR, f)
        y, sr = librosa.load(path, sr=CFG['SR'])
        mel, mfcc, _ = extract_features(y)
        
        o_probs = model.predict([mel[np.newaxis,...], mfcc[np.newaxis,...]], verbose=0)[0]
        idx = np.argmax(o_probs)
        detected = ORGANS_LIST[idx]
        conf = o_probs[idx]
        
        print(f"File: {f}")
        print(f"  Detected: {detected} ({conf:.4f})")
        print(f"  Probs: {dict(zip(ORGANS_LIST, o_probs))}")
        print("-" * 30)

if __name__ == "__main__":
    test_local()
