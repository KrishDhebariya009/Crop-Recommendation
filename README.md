#  Crop Recommendation System For Indian Agriculture.

This project helps farmers **decide which crop to grow** and **when to sell it** for maximum profit.  
It includes a Flask web interface and can be run **with or without Docker**.

---

##  Project Structure

```
├── data/                # Datasets used by the app
├── mappings/            # Mapping files (state, crop, etc.)
├── models/              # Pre-trained ML models (.pkl files)
├── static/              # CSS, JS, and image files for UI
├── templates/           # HTML templates for the web UI
├── app.py               # Flask main application
├── requirements.txt     # Python dependencies
├── Dockerfile           # Docker build instructions
├── .dockerignore        # Files to exclude from Docker image
├── .gitignore           # Files to exclude from Git
└── README.md            # Project documentation
```

---

## ⚙️ Run Locally (Without Docker)

### 1️ Create Virtual Environment
```bash
python -m venv venv
```

### 2️ Activate Environment
For **PowerShell (Windows):**
```bash
venv\Scripts\Activate.ps1
```

If you get an execution policy error, run:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
venv\Scripts\Activate.ps1
```

For **CMD (Windows):**
```bash
venv\Scripts\activate.bat
```

For **Linux/macOS:**
```bash
source venv/bin/activate
```

---

### 3️ Install Dependencies
```bash
pip install -r requirements.txt
```

---

### 4️ Run the Application
Make sure this line is **active** in your `app.py`:
```python
if __name__ == '__main__':
    app.run(debug=True)
```

Then start the app:
```bash
python app.py
```

The app will be available at:  
 http://127.0.0.1:5000/

---

##  Run Using Docker

### 1️ Build Docker Image
```bash
docker build -t crop-recommendation-app .
```

---

### 2️ Run Docker Container
```bash
docker run -p 5000:5000 crop-recommendation-app
```

Make sure this line is **active** in your `app.py` when running with Docker:
```python
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
```

The app will be available at:  
 http://localhost:5000/

---

##  Clean Up Docker (Optional)

To stop and remove containers:
```bash
docker ps -a
docker stop <container_id>
docker rm <container_id>
```

To remove old images:
```bash
docker images
docker rmi <image_id> -f
```

---

##  Notes

- The project is tested on **Python 3.10** and **Docker Desktop (Windows)**.
- Avoid committing large model or dataset files to GitHub.
- Make sure `.gitignore` and `.dockerignore` exclude unnecessary files.


---

 **Now your project can be easily run both locally and via Docker — ready to push to GitHub.**
