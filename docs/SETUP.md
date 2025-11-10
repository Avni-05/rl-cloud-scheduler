# Setup Guide

## Prerequisites

- Python 3.10+
- Node.js 16+
- npm 8+

## Backend Setup

### 1. Create Virtual Environment

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

If PyTorch installation fails:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Generate Training Data

```bash
python -c "from simulator.job_generator import generate_job_traces; generate_job_traces(50, 'data/job_traces.json')"
```

### 4. Train DQN Model (Optional)

```bash
python training/train_dqn.py
```

Or use Jupyter:
```bash
jupyter notebook notebooks/02_train_dqn.ipynb
```

### 5. Start Backend Server

```bash
python app.py
```

Server runs on `http://localhost:5000`

---

## Frontend Setup

### 1. Install Dependencies

```bash
cd frontend
npm install
```

### 2. Configure Tailwind CSS

Create `tailwind.config.js`:
```javascript
module.exports = {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: { extend: {} },
  plugins: [],
}
```

Create `postcss.config.js`:
```javascript
module.exports = {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
}
```

### 3. Update index.css

```css
@tailwind base;
@tailwind components;
@tailwind utilities;
```

### 4. Start Development Server

```bash
npm start
```

Opens automatically at `http://localhost:3000`

---

## Verification

### Test Backend

```bash
# In backend directory with venv activated
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "from models.dqn_agent import DQNAgent; print('DQN: OK')"
curl http://localhost:5000
```

### Test Frontend

Open browser to `http://localhost:3000`
- Should see dark themed interface
- No console errors (F12)

---

## Common Issues

### Port Already in Use

**Backend:**
Edit `app.py`:
```python
app.run(host='0.0.0.0', port=5001)
```

**Frontend:**
```bash
set PORT=3001
npm start
```

### CORS Errors

Check Flask-CORS is installed:
```bash
pip show flask-cors
```

Verify backend is running on port 5000.

### Tailwind Not Working

```bash
npm uninstall tailwindcss
npm install -D tailwindcss@3.3.0 postcss autoprefixer
npx tailwindcss init -p
```

---

## Development Workflow

1. **Backend** (Terminal 1):
   ```bash
   cd backend
   venv\Scripts\activate
   python app.py
   ```

2. **Frontend** (Terminal 2):
   ```bash
   cd frontend
   npm start
   ```

3. **Jupyter** (Terminal 3 - Optional):
   ```bash
   cd backend
   venv\Scripts\activate
   jupyter notebook
   ```

---

## Next Steps

- Check [API.md](API.md) for API documentation
- Check [ARCHITECTURE.md](ARCHITECTURE.md) for system design
- Run notebooks for data exploration and analysis