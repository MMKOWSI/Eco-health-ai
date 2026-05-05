import os
import numpy as np
import tensorflow as tf
from app import extract_features, get_model, ORGAN_CONDITIONS, COND_DISPLAY
from train import gen_audio
import warnings
warnings.filterwarnings('ignore')

def verify_pipeline():
    print("="*50)
    print("   SYSTEM PIPELINE VERIFICATION")
    print("="*50)
    
    # 1. Model Loading Check
    for organ in ['heart', 'liver', 'kidney']:
        try:
            model = get_model(organ)
            print(f"[OK] {organ.capitalize()} model loaded.")
        except Exception as e:
            print(f"[FAIL] {organ.capitalize()} model loading error: {e}")
            return

    # 2. End-to-End Test for Liver
    print("-" * 50)
    print("Running end-to-end test (Liver - Cirrhosis)...")
    try:
        organ = 'liver'
        cond = 'cirrhosis'
        
        # Generation
        audio, sr = gen_audio(organ, cond, seed=123)
        print(f"[OK] Audio generated (shape: {audio.shape})")
        
        # Feature Extraction
        mel_in, mfcc_in, mel_db = extract_features(audio)
        print(f"[OK] Features extracted (Mel: {mel_in.shape}, MFCC: {mfcc_in.shape})")
        
        # Prediction
        model = get_model(organ)
        mel_b = mel_in[np.newaxis, ...]
        mfcc_b = mfcc_in[np.newaxis, ...]
        
        raw = model.predict([mel_b, mfcc_b], verbose=0)
        probs = np.array(raw[0]).flatten()
        pred_i = np.argmax(probs)
        pred_cond = ORGAN_CONDITIONS[organ][pred_i]
        
        print(f"[OK] Prediction complete.")
        print(f"Target Condition    : {cond}")
        print(f"Predicted Condition : {pred_cond}")
        print(f"Confidence Level    : {probs[pred_i]*100:.2f}%")
        
        if pred_cond == cond:
            print("\n>>> PIPELINE VERIFIED SUCCESSFULLY <<<")
        else:
            print("\n>>> WARNING: Mismatch in Prediction (Model Accuracy Issue?) <<<")

    except Exception as e:
        print(f"[ERROR] Pipeline execution crashed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_pipeline()
