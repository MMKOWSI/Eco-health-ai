# 🖥️ Visual Studio Code: Project Execution Guide

This guide will help you run and develop the **Organ Health AI** project with maximum efficiency.

---

## 🛠️ Phase 1: Environment Setup

1. **Open VS Code**: Open the folder `e:\project\organ health originals`.
2. **Terminal**: Open a new terminal (`Ctrl + ` `).
3. **Virtual Environment** (Recommended):
   ```powershell
   cd "organ health"
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

---

## 🚀 Phase 2: Running the Project

### Method A: One-Click Execution (Recommended)
1. Go to the **Run and Debug** view in the Sidebar (`Ctrl+Shift+D`).
2. Select **"Python: Organ Health Diagnostics (FastAPI)"** from the dropdown.
3. Press **F5**.
   - This will start the server on `http://localhost:8000`.
   - The `--reload` flag is enabled, so the server will restart automatically if you change any `.py` files.

### Method B: Manual Command
```powershell
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🌐 Phase 3: Accessing the Dashboard

Once the terminal shows `INFO: Uvicorn running on http://0.0.0.0:8000`, open your browser to:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## ⚡ Pro-Tips for Ease of Work

- **Debugging**: Set breakpoints in `app.py` or `core_logic.py` while running with **F5**. You can inspect variables and step through the diagnostic logic in real-time.
- **Frontend Live Refresh**: Since the frontend is served at the root, you can modify `static/index.html` or `static/style.css` and simply refresh your browser to see changes instantly.
- **Clean Explorer**: We've configured VS Code to hide `__pycache__` and temporary WAV files to keep your workspace tidy.

---

> [!IMPORTANT]
> Always ensure you are in the `/organ health` directory before running the server, as paths to models and static assets are relative to that folder.
