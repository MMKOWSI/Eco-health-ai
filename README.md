# EchoHealth AI - Organ Health Diagnostic System

EchoHealth AI is a state-of-the-art acoustic diagnostic system that uses deep learning to analyze ultrasound signals for Heart, Liver, and Kidney health.

## 🚀 Features
- **Multi-Organ Support**: Specialized models for Heart, Liver, and Kidney.
- **High Accuracy**: CNN-BiLSTM hybrid architecture achieving >90% diagnostic confidence.
- **Explainable AI (XAI)**: Includes Mel-Spectrograms and Grad-CAM heatmaps to visualize the AI's decision-making process.
- **Interactive Dashboard**: Modern glassmorphism UI for seamless file processing and results visualization.

## 🛠️ Technology Stack
- **Backend**: FastAPI (Python)
- **AI/ML**: TensorFlow 2.x, Librosa, Scikit-learn
- **Frontend**: Vanilla HTML5, CSS3, JavaScript
- **Signal Processing**: MFCC & Mel-Spectrogram feature extraction

## 📂 Project Structure
- `app.py`: FastAPI server and unified API endpoint.
- `train.py`: Enhanced training pipeline with data augmentation and optimized BiLSTM-CNN model.
- `static/`: Frontend assets (HTML, CSS, JS).
- `models/`: Trained H5 model files for each organ.
- `demo_samples/`: High-quality synthetic samples for system testing.
- `verify_system.py`: End-to-end pipeline validation script.

## 🏁 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the System
```bash
python app.py
```
Then navigate to **`http://localhost:8000/static/index.html`** in your browser.

### 3. Training/Updating Models
To retrain the models with fresh parameters:
```bash
python train.py
```

## 🧪 Verification
You can verify the entire pipeline (generation -> extraction -> prediction) using:
```bash
python verify_system.py
```

---
*Developed as part of the EchoHealth Acoustic Diagnostic Research initiative.*
