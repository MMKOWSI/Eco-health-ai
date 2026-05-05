import os
import numpy as np
import librosa
import tensorflow as tf
from app import extract_features, get_model, ORGAN_CONDITIONS
import warnings
warnings.filterwarnings('ignore')

# Use the same generation logic from train.py to create internal test samples
from train import gen_audio

def evaluate_organ_accuracy(organ):
    print(f"\nEvaluating {organ.capitalize()} Model...")
    conditions = ORGAN_CONDITIONS[organ]
    model = get_model(organ)
    
    correct = 0
    total = 0
    num_test_per_class = 10 
    
    for cond in conditions:
        for i in range(num_test_per_class):
            # Use seeds that were NOT used in training (training used N=40)
            seed = 1000 + i + abs(hash(organ+cond)) % 10000
            try:
                audio, sr = gen_audio(organ, cond, seed=seed)
                mel_in, mfcc_in = extract_features(audio)[:2]
                
                mel_b = mel_in[np.newaxis, ...]
                mfcc_b = mfcc_in[np.newaxis, ...]
                
                raw = model.predict([mel_b, mfcc_b], verbose=0)
                pred_i = np.argmax(raw[0])
                pred_cond = conditions[pred_i]
                
                if pred_cond == cond:
                    correct += 1
                total += 1
            except Exception as e:
                print(f"Error testing {organ} {cond} {seed}: {e}")
                
    acc = (correct / total) * 100 if total > 0 else 0
    print(f"{organ.capitalize()} Model Accuracy: {acc:.2f}% ({correct}/{total})")
    return acc

if __name__ == "__main__":
    accuracies = []
    for organ in ['heart', 'liver', 'kidney']:
        acc = evaluate_organ_accuracy(organ)
        accuracies.append(acc)
    
    print("\n" + "="*50)
    print("      OVERALL MODEL ACCURACY REPORT")
    print("="*50)
    print(f"Average System Accuracy: {np.mean(accuracies):.2f}%")
    print("="*50)
