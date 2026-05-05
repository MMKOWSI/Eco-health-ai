import requests
import base64
import os

url = "http://127.0.0.1:7860/api/predict"
file_path = "e:/project/organ health originals/organ health/test_heart.wav"

with open(file_path, 'rb') as f:
    files = {'file': f}
    data = {'organ': 'heart'}
    print("Testing backend API...")
    res = requests.post(url, files=files, data=data)
    
    if res.status_code == 200:
        res_data = res.json()
        print("Success!", res_data['condition'])
        
        # Save visuals
        for key in ['cm_image', 'roc_image', 'loss_image', 'spec_image', 'gcam_image']:
            if key in res_data:
                b64_str = res_data[key].split(',')[1] if ',' in res_data[key] else res_data[key]
                img_data = base64.b64decode(b64_str)
                with open(f"C:/Users/ARASU/.gemini/antigravity/brain/ee26d7c3-dc2a-479f-ba5b-d411fe204689/{key}.png", 'wb') as img:
                    img.write(img_data)
        print("Metrics graphs saved successfully!")
    else:
        print("Failed:", res.text)
