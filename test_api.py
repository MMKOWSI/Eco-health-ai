import requests

url = "http://127.0.0.1:8000/api/predict"
file_path = "train_sample_heart.wav"

with open(file_path, "rb") as f:
    files = {"file": (file_path, f, "audio/wav")}
    data = {"organ": "heart"}
    response = requests.post(url, files=files, data=data)

if response.status_code == 200:
    res = response.json()
    print("=" * 40)
    print("   AI DIAGNOSTIC RESULT")
    print("=" * 40)
    print(f"Condition : {res.get('condition')}")
    print(f"Confidence: {res.get('confidence') * 100:.2f}%")
    print(f"Severity  : {res.get('severity')}")
    print("-" * 40)
    probs = res.get('probabilities', {})
    for cond, prob in sorted(probs.items(), key=lambda item: item[1], reverse=True):
        print(f"{cond:<15}: {prob * 100:.2f}%")
    print("=" * 40)
else:
    print(f"Error: {response.status_code}")
    print(response.text)
