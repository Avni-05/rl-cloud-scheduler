# System Architecture

## Overview

The RL Cloud Scheduler is a full-stack application implementing deep reinforcement learning for cloud job scheduling optimization.

```
┌─────────────┐         ┌─────────────┐         ┌─────────────┐
│   React     │  HTTP   │   Flask     │  Python │   PyTorch   │
│  Frontend   │ ◄─────► │    API      │ ◄─────► │    DQN      │
│ (Port 3000) │         │ (Port 5000) │         │   Model     │
└─────────────┘         └─────────────┘         └─────────────┘
```

---

## Backend Architecture

### Core Components

#### 1. Models Layer (`models/`)

**Job (`job.py`)**
- Represents a cloud computing job
- Properties: ID, arrival time, duration, resource demands, priority, type
- Methods: Lifecycle management, aging, state serialization

**CloudResourceModel (`resource_model.py`)**
- Manages CPU and memory allocation
- Tracks energy consumption
- Implements resource allocation/release logic

**MultiQueue (`resource_model.py`)**
- Three-level priority queue (HIGH/MEDIUM/LOW)
- Implements aging mechanism
- Prevents starvation

**DQNAgent (`dqn_agent.py`)**
- PyTorch-based Deep Q-Network
- Architecture: Input(8) → FC(128) → FC(64) → FC(32) → Output(10)
- Features: Experience replay, target network, Double DQN
- Optimizer: Adam
- Loss: Huber (SmoothL1)

#### 2. Simulator Layer (`simulator/`)

**CloudSimulator (`cloud_simulator.py`)**
- Discrete-time event simulator
- Manages job lifecycle
- Collects metrics and timeline data
- Supports all scheduler types

**JobGenerator (`job_generator.py`)**
- Generates synthetic job traces
- Three job types: CPU-bound, IO-bound, Mixed
- Reproducible with seed
- Configurable workload patterns

#### 3. Schedulers Layer (`schedulers/`)

**Baseline Schedulers (`baseline.py`)**
- FCFS: First-Come-First-Served
- SJF: Shortest Job First
- RR: Round Robin with time quantum
- Priority: Priority-based scheduling

**DQN Scheduler (`dqn_scheduler.py`)**
- Uses trained DQN agent
- State representation: 8-dimensional vector
- Action: Select job from ready queue
- Reward: Multi-objective (performance + fairness + energy)

**PPO Scheduler (`ppo_scheduler.py`)**
- Heuristic-based (no neural network)
- Scoring function: priority + waiting time + efficiency
- Lightweight alternative to DQN

#### 4. Training Layer (`training/`)

**DQN Trainer (`train_dqn.py`)**
- Offline reinforcement learning
- Trains on generated job traces
- Implements epsilon-greedy exploration
- Saves trained model

**Replay Buffer (`replay_buffer.py`)**
- Stores transitions (s, a, r, s', done)
- Uniform random sampling
- Optional prioritized experience replay

#### 5. API Layer (`app.py`)

**Flask REST API**
- Endpoints for training, simulation, comparison
- CORS enabled for frontend
- JSON request/response
- Error handling and validation

---

## Frontend Architecture

### React Application (`frontend/src/`)

**Main Component (`App.js`)**
- Single-page application
- State management with React hooks
- Axios for API communication
- Real-time updates

**Key Features:**
- Control Panel: Scheduler selection, policy sliders
- Job Queue: Visual display of jobs with color coding
- Metrics Dashboard: Real-time performance metrics
- Charts: Timeline and comparison visualizations (Recharts)
- Responsive design with Tailwind CSS

---

## Data Flow

### Training Flow

```
Job Generator
    ↓
Generate Traces (50 episodes)
    ↓
Save to JSON
    ↓
DQN Trainer
    ↓
  ┌─────────────────┐
  │ For each episode│
  │  1. Load jobs   │
  │  2. Simulate    │
  │  3. Collect     │
  │     transitions │
  │  4. Train DQN   │
  │  5. Update ε    │
  └─────────────────┘
    ↓
Save Trained Model (.pth)
```

### Simulation Flow

```
User selects scheduler
    ↓
Frontend sends API request
    ↓
Backend creates simulator
    ↓
Load job trace
    ↓
  ┌──────────────────────┐
  │ Simulation Loop      │
  │ (discrete time steps)│
  │                      │
  │ For each time step:  │
  │  1. Process arrivals │
  │  2. Update running   │
  │  3. Handle preemption│
  │  4. Update waiting   │
  │  5. Apply aging      │
  │  6. Schedule new job │
  │  7. Record metrics   │
  └──────────────────────┘
    ↓
Calculate final metrics
    ↓
Return results to frontend
    ↓
Display metrics and charts
```

### DQN Decision Flow

```
Ready Queue + Resources + Completed Jobs
    ↓
Extract State (8 features)
    ↓
  [Queue Length, Avg Wait, CPU%, Memory%,
   CPU Ratio, IO Ratio, Mixed Ratio, Fairness]
    ↓
Forward Pass through DQN
    ↓
Q-values for each action
    ↓
Select action (ε-greedy or greedy)
    ↓
Return selected job
```

---

## State Representation (DQN)

The DQN uses an 8-dimensional state vector:

1. **Queue Length** (normalized 0-1): Current ready queue size
2. **Average Waiting Time** (normalized 0-1): Avg wait of queued jobs
3. **CPU Availability** (0-1): Available CPU / Total CPU
4. **Memory Availability** (0-1): Available Memory / Total Memory
5. **CPU Job Ratio** (0-1): Proportion of CPU-bound jobs
6. **IO Job Ratio** (0-1): Proportion of IO-bound jobs
7. **Mixed Job Ratio** (0-1): Proportion of mixed jobs
8. **Fairness Score** (0-1): Inverse coefficient of variation

---

## Reward Function

```
reward = -α × avg_waiting_time
         -β × energy_consumption
         +γ × fairness_bonus
         +δ × completion_reward
```

Where:
- α, β, γ, δ are policy weights (user-configurable)
- Fairness bonus = 100 / (1 + variance/10)
- Completion reward = num_completed × 2

---

## Key Design Decisions

### 1. Offline RL Training
- Train on pre-generated traces
- Faster than online learning
- More stable training
- Can replay experiences

### 2. Multi-Objective Optimization
- Balance conflicting goals
- User-configurable weights
- Real-time policy adjustment

### 3. Multi-Queue with Aging
- Prevents starvation
- Fair resource allocation
- Dynamic priority promotion

### 4. Discrete-Time Simulation
- Simplified implementation
- Deterministic results
- Easy to debug and verify

### 5. RESTful API
- Decoupled frontend/backend
- Easy to extend
- Support for multiple clients

---

## Scalability Considerations

### Current Limitations
- Single-threaded simulation
- In-memory state management
- Local file storage

### Potential Improvements
- Parallel simulation with multiprocessing
- Database for job traces and results
- Distributed training with Ray/RLlib
- GPU acceleration for DQN
- Real-time streaming updates (WebSocket)

---

## Technology Stack

**Backend:**
- Python 3.10+
- PyTorch 2.1.0 (Deep Learning)
- Flask 3.0.0 (Web Framework)
- NumPy, Pandas (Data Processing)
- Matplotlib, Seaborn (Visualization)

**Frontend:**
- React 18.2.0 (UI Framework)
- Tailwind CSS 3.3.0 (Styling)
- Recharts 2.10.0 (Charts)
- Axios 1.6.0 (HTTP Client)
- Lucide React (Icons)

**Development:**
- Jupyter Notebooks (Analysis)
- Git (Version Control)
- npm/pip (Package Management)

---

## Security Considerations

**Current Implementation:**
- Development mode only
- No authentication
- Local deployment only
- CORS limited to localhost

**Production Recommendations:**
- Add authentication (JWT)
- Rate limiting
- Input validation
- HTTPS/TLS
- Environment variables for secrets
- Database for persistent storage