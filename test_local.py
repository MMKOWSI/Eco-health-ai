import numpy as np
import librosa
from app import extract_features, get_model, ORGAN_CONDITIONS, COND_DISPLAY, SEVERITY_MAP

file_path = "train_sample_heart.wav"
organ = "heart"

y, sr = librosa.load(file_path, sr=22050, mono=True)
mel_in, mfcc_in, mel_db = extract_features(y)

mel_b  = mel_in[np.newaxis,...]
mfcc_b = mfcc_in[np.newaxis,...]

model = get_model(organ)
raw = model.predict([mel_b, mfcc_b], verbose=0)
probs = [float(x) for x in np.array(raw[0]).flatten()]

pred_i = int(np.argmax(probs))
conds = ORGAN_CONDITIONS[organ]
condition = str(conds[pred_i])
confidence = float(probs[pred_i])
severity = SEVERITY_MAP.get(condition, "Normal")

print("\n" + "="*50)
print("  ORGAN HEALTH AI - DIAGNOSTIC RESULT")
print("="*50)
print(f"File Uploaded: {file_path}")
print(f"Target Organ : {organ.capitalize()}\n")
print(f"Predicted Condition : {COND_DISPLAY.get(condition, condition)}")
print(f"Confidence Level    : {confidence * 100:.2f}%")
print(f"Severity Assessment : {severity}")
print("-" * 50)
print("Class Probabilities:")
probs_pct = {COND_DISPLAY[c]: float(p) for c, p in zip(conds, probs)}
for cond, prob in sorted(probs_pct.items(), key=lambda item: item[1], reverse=True):
    print(f"  {cond:<15}: {prob * 100:>6.2f}%")
print("="*50)
