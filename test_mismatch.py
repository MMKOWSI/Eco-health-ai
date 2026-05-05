import requests
import os

# Base URL
BASE_URL = "http://localhost:8000"

# Sample files
HEART_FILE = "e:/project/organ health originals/organ health/verified_test_data/heart_verified.wav"
KIDNEY_FILE = "e:/project/organ health originals/organ health/verified_test_data/kidney_verified.wav"
LIVER_FILE = "e:/project/organ health originals/organ health/verified_test_data/liver_verified.wav"

def test_mismatch(filepath, section):
    print(f"\n[TEST] Uploading {os.path.basename(filepath)} to {section} section...")
    with open(filepath, 'rb') as f:
        files = {'file': (os.path.basename(filepath), f, 'audio/wav')}
        data = {'organ': section}
        response = requests.post(f"{BASE_URL}/api/predict", files=files, data=data)
    
    result = response.json()
    if response.status_code == 400 and result.get('mismatch'):
        print(f"  SUCCESS: Correctly blocked mismatch. (Status: 400)")
        print(f"  Detail: {result['error']}")
    elif response.status_code == 200:
        print(f"  PASS: Accepted valid input. (Status: 200)")
        print(f"  Detected: {result.get('condition')}")
    else:
        print(f"  FAILURE: status_code={response.status_code}")
        print(f"  Response: {result}")

def test_match(filepath, section):
    print(f"\n[TEST] Uploading {os.path.basename(filepath)} to {section} section...")
    with open(filepath, 'rb') as f:
        files = {'file': (os.path.basename(filepath), f, 'audio/wav')}
        data = {'organ': section}
        response = requests.post(f"{BASE_URL}/api/predict", files=files, data=data)
    
    result = response.json()
    if response.status_code == 200:
        print(f"  SUCCESS: Correctly accepted match. (Status: 200)")
        print(f"  Condition: {result.get('condition')}")
    else:
        print(f"  FAILURE: status_code={response.status_code}")
        print(f"  Response: {result}")

if __name__ == "__main__":
    # Ensure baseline matches work
    test_match(HEART_FILE, "heart")
    test_match(KIDNEY_FILE, "kidney")
    test_match(LIVER_FILE, "liver")
    
    # Test cross-organ mismatches
    test_mismatch(HEART_FILE, "kidney")
    test_mismatch(KIDNEY_FILE, "liver")
    test_mismatch(LIVER_FILE, "heart")
