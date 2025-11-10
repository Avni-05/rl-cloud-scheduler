# RL-Enhanced Cloud Job Scheduler

A production-grade cloud job scheduling system using **Deep Q-Learning (DQN) with PyTorch**, implementing reinforcement learning for multi-objective optimization of performance, fairness, and energy consumption.

## 🎯 Project Overview

This system implements:
- **Deep Q-Network (DQN)** with PyTorch (3-layer neural network: 128→64→32 neurons)
- **6 Scheduling Algorithms**: FCFS, SJF, Round Robin, Priority, DQN, PPO
- **Job Classification**: CPU-bound, IO-bound, Mixed workloads
- **Multi-Queue System**: High/Medium/Low priority queues with aging mechanism
- **Energy Optimization**: Real-time energy consumption tracking
- **User Policy Sliders**: Dynamic Performance/Fairness/Energy tuning
- **Offline RL Training**: Train on 50 episodes, deploy with exploration off

---

## 📋 Prerequisites

Your system already has:
- ✅ Python 3.10.10
- ✅ Node.js v22.16.0
- ✅ npm 10.9.2

---

## 🚀 Installation Guide

### Step 1: Create Project Directory

```bash
# Navigate to your Desktop
cd Desktop

# Create project folder
mkdir rl-cloud-scheduler
cd rl-cloud-scheduler
```

### Step 2: Set Up Backend

```bash
# Create backend directory
mkdir backend
cd backend

# Create virtual environment using YOUR Python 3.10
C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe -m venv venv

# Activate virtual environment
# For Command Prompt:
venv\Scripts\activate.bat

# For PowerShell (if above doesn't work):
venv\Scripts\Activate.ps1

# Your prompt should now show (venv)
```

### Step 3: Install Python Dependencies

Create `requirements.txt`:

```txt
flask==3.0.0
flask-cors==4.0.0
torch==2.1.0
torchvision==0.16.0
torchaudio==2.1.0
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
tqdm==4.66.1
jupyter==1.0.0
notebook==7.0.6
```

Install dependencies:

```bash
pip install -r requirements.txt

# If torch installation fails, use CPU-only version:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Step 4: Create Backend Directory Structure

```bash
# From backend folder
mkdir models
mkdir schedulers
mkdir simulator
mkdir training
mkdir data
mkdir saved_models
mkdir notebooks

# Create __init__.py files
type nul > models\__init__.py
type nul > schedulers\__init__.py
type nul > simulator\__init__.py
type nul > training\__init__.py
```

### Step 5: Create Backend Files

Copy all the backend files I provided into their respective directories:

- `config.py` → `backend/config.py`
- `app.py` → `backend/app.py`
- `models/job.py` → `backend/models/job.py`
- `models/resource_model.py` → `backend/models/resource_model.py`
- `models/dqn_agent.py` → `backend/models/dqn_agent.py`
- `simulator/job_generator.py` → `backend/simulator/job_generator.py`
- `simulator/cloud_simulator.py` → `backend/simulator/cloud_simulator.py`
- `schedulers/baseline.py` → `backend/schedulers/baseline.py`
- `schedulers/dqn_scheduler.py` → `backend/schedulers/dqn_scheduler.py`
- `schedulers/ppo_scheduler.py` → `backend/schedulers/ppo_scheduler.py`
- `training/train_dqn.py` → `backend/training/train_dqn.py`

### Step 6: Set Up React Frontend

```bash
# Go back to project root
cd ..

# Create React app
npx create-react-app frontend

# Navigate to frontend
cd frontend

# Install dependencies
npm install recharts lucide-react axios
npm install -D tailwindcss postcss autoprefixer

# Initialize Tailwind
npx tailwindcss init -p
```

### Step 7: Configure Tailwind CSS

Create/edit `frontend/tailwind.config.js`:

```javascript
module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {},
  },
  plugins: [],
}
```

Replace `frontend/src/index.css`:

```css
@tailwind base;
@tailwind components;
@tailwind utilities;
```

### Step 8: Create Frontend Files

Replace these files with the code I provided:

- `frontend/src/App.js` → Copy from my artifact
- `frontend/src/index.js` → Copy from my artifact
- `frontend/public/index.html` → Copy from my artifact
- `frontend/package.json` → Copy from my artifact

---

## 🎮 Running the Application

### Terminal 1: Generate Training Data & Train Model

```bash
# Navigate to backend
cd backend
venv\Scripts\activate

# Generate job traces
python -c "from simulator.job_generator import generate_job_traces; generate_job_traces(50, 'data/job_traces.json')"

# Train DQN model (takes 2-5 minutes)
python training/train_dqn.py
```

You should see:
```
Starting DQN Training
Episodes: 30
Training... [Progress bar]
Training Complete!
Model saved to: saved_models/dqn_model.pth
```

### Terminal 2: Start Backend Server

```bash
# In backend folder (with venv activated)
python app.py
```

You should see:
```
RL Cloud Scheduler API Server
Job traces: 50
DQN model: Loaded
Starting server on http://localhost:5000
```

### Terminal 3: Start Frontend

```bash
# Open NEW terminal
cd frontend
npm start
```

Browser will open automatically at `http://localhost:3000`

---

## 📊 Using the Application

### 1. Train the Model (if not already done)
- Click **"Train DQN Model"** button
- Wait 2-5 minutes for training to complete
- See "✓ Training complete!" message

### 2. Adjust Policy Objectives
Use sliders to set priorities:
- **Performance**: Minimize waiting time
- **Fairness**: Balance wait times across jobs  
- **Energy**: Minimize power consumption

### 3. Run Simulation
- Select scheduler (FCFS, SJF, RR, Priority, DQN, PPO)
- Click **"Run Simulation"**
- View metrics and charts

### 4. Compare All Schedulers
- Click **"Compare All Schedulers"**
- See side-by-side performance comparison
- DQN should perform best for balanced policies

### 5. Explore Different Workloads
- Use "Job Trace" slider to test different episodes
- Each trace has different job mixes (CPU/IO/Mixed)

---

## 🧪 Testing the Deep Learning

### Verify PyTorch is Working

```bash
cd backend
venv\Scripts\activate
python
```

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Test DQN
from models.dqn_agent import DQNAgent
agent = DQNAgent(state_size=8, action_size=10)
print(f"Model device: {agent.device}")
print(f"Network: {agent.q_network}")
```

You should see your neural network architecture!

### View Training in Jupyter Notebook

```bash
cd backend
venv\Scripts\activate
jupyter notebook
```

Create new notebook and run:

```python
import json
import matplotlib.pyplot as plt

# Load training data
with open('data/job_traces.json', 'r') as f:
    traces = json.load(f)

print(f"Number of traces: {len(traces)}")
print(f"First trace has {len(traces[0])} jobs")

# Visualize job types
from collections import Counter
all_jobs = [job for trace in traces for job in trace]
types = Counter(job['type'] for job in all_jobs)

plt.bar(types.keys(), types.values())
plt.title('Job Type Distribution')
plt.show()
```

---

## 📁 Final Project Structure

```
rl-cloud-scheduler/
├── backend/
│   ├── venv/                    # Python virtual environment
│   ├── config.py                # Configuration
│   ├── app.py                   # Flask API server
│   ├── requirements.txt         # Python dependencies
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── job.py              # Job class
│   │   ├── resource_model.py   # Cloud resources
│   │   └── dqn_agent.py        # PyTorch DQN (THE DEEP LEARNING!)
│   │
│   ├── schedulers/
│   │   ├── __init__.py
│   │   ├── baseline.py         # FCFS, SJF, RR, Priority
│   │   ├── dqn_scheduler.py    # DQN scheduler
│   │   └── ppo_scheduler.py    # PPO heuristic
│   │
│   ├── simulator/
│   │   ├── __init__.py
│   │   ├── cloud_simulator.py  # Main simulation engine
│   │   └── job_generator.py    # Job trace generation
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   └── train_dqn.py        # Offline training script
│   │
│   ├── data/
│   │   └── job_traces.json     # Training data
│   │
│   ├── saved_models/
│   │   └── dqn_model.pth       # Trained PyTorch model
│   │
│   └── notebooks/              # Jupyter notebooks
│
├── frontend/
│   ├── node_modules/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.js             # Main React component
│   │   ├── index.js
│   │   └── index.css          # Tailwind CSS
│   ├── package.json
│   └── tailwind.config.js
│
└── README.md
```

---

## 🔬 About the Deep Learning

### The DQN Architecture

```
Input (8 neurons): State representation
    ↓
Hidden Layer 1 (128 neurons) + ReLU + BatchNorm + Dropout(0.2)
    ↓
Hidden Layer 2 (64 neurons) + ReLU + BatchNorm + Dropout(0.2)
    ↓
Hidden Layer 3 (32 neurons) + ReLU
    ↓
Output (10 neurons): Q-values for each action
```

### Features:
- **Xavier Initialization**: Better weight initialization
- **Batch Normalization**: Stabilizes training
- **Dropout**: Prevents overfitting
- **Experience Replay**: Breaks correlation in sequential data
- **Target Network**: Stabilizes Q-learning
- **Double DQN**: Reduces overestimation bias
- **Adam Optimizer**: Adaptive learning rate
- **Huber Loss**: Robust to outliers

This is a **real deep neural network** using PyTorch, not a simplified version!

---

## 🐛 Troubleshooting

### Backend won't start
```bash
# Check Python version
python --version

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Frontend won't start
```bash
# Delete node_modules and reinstall
rmdir /s /q node_modules
npm install
```

### Torch not found
```bash
# Install CPU version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### CORS errors
- Make sure backend is running on port 5000
- Check Flask-CORS is installed: `pip show flask-cors`

---

## 📚 Next Steps

1. **Experiment with hyperparameters** in `config.py`
2. **Create custom job traces** with different patterns
3. **Extend the DQN** with more layers or techniques
4. **Add more schedulers** (EDF, Multi-Level Feedback Queue, etc.)
5. **Implement GPU acceleration** for faster training

---

## 🎓 Learning Resources

- **PyTorch Tutorials**: https://pytorch.org/tutorials/
- **Deep RL**: Sutton & Barto - "Reinforcement Learning"
- **DQN Paper**: "Playing Atari with Deep Reinforcement Learning" (Mnih et al., 2013)

---

## ✅ Success Checklist

- [ ] Virtual environment activated
- [ ] All Python packages installed
- [ ] Job traces generated (50 episodes)
- [ ] DQN model trained successfully
- [ ] Backend server running on port 5000
- [ ] Frontend running on port 3000
- [ ] Can train model via UI
- [ ] Can run simulations
- [ ] Can compare all schedulers
- [ ] Charts displaying correctly

---

**Congratulations!** You now have a production-grade RL-powered cloud scheduler with real deep learning! 🎉