# API Documentation

Base URL: `http://localhost:5000/api`

## Endpoints

### 1. Health Check

**GET** `/`

Check if API is running.

**Response:**
```json
{
  "message": "RL Cloud Scheduler API",
  "version": "1.0.0",
  "endpoints": [...]
}
```

---

### 2. Model Status

**GET** `/api/model-status`

Check if DQN model is trained and ready.

**Response:**
```json
{
  "is_trained": true,
  "model_path": "/path/to/model.pth",
  "stats": {
    "epsilon": 0.0,
    "training_step": 1500,
    "buffer_size": 10000,
    "device": "cpu"
  }
}
```

---

### 3. Get Job Traces

**GET** `/api/job-traces`

Retrieve all available job traces.

**Response:**
```json
{
  "traces": [[...], [...], ...],
  "count": 50
}
```

---

### 4. Train DQN Model

**POST** `/api/train`

Train the DQN model on job traces.

**Request Body:**
```json
{
  "num_episodes": 30,
  "policy_weights": {
    "performance": 0.5,
    "fairness": 0.3,
    "energy": 0.2
  }
}
```

**Response:**
```json
{
  "success": true,
  "message": "Training complete",
  "stats": {
    "final_epsilon": 0.01,
    "num_episodes": 30,
    "avg_reward": 125.5
  }
}
```

---

### 5. Run Simulation

**POST** `/api/simulate`

Run simulation with specified scheduler.

**Request Body:**
```json
{
  "scheduler_type": "DQN",
  "trace_index": 0,
  "quantum": 5,
  "policy_weights": {
    "performance": 0.5,
    "fairness": 0.3,
    "energy": 0.2
  }
}
```

**Scheduler Types:**
- `FCFS` - First-Come-First-Served
- `SJF` - Shortest Job First
- `RR` - Round Robin
- `Priority` - Priority Scheduling
- `DQN` - Deep Q-Network (requires trained model)
- `PPO` - PPO Heuristic

**Response:**
```json
{
  "success": true,
  "scheduler": "DQN",
  "results": {
    "completed_jobs": [...],
    "metrics": {
      "avgWaitingTime": 15.23,
      "avgTurnaroundTime": 45.67,
      "throughput": 0.0234,
      "fairness": 0.856,
      "energyConsumption": 1234.56,
      "cpuUtilization": 78.9,
      "memoryUtilization": 65.4
    },
    "timeline": [...]
  }
}
```

---

### 6. Compare Schedulers

**POST** `/api/compare`

Compare all schedulers on same job trace.

**Request Body:**
```json
{
  "trace_index": 0,
  "quantum": 5,
  "policy_weights": {
    "performance": 0.5,
    "fairness": 0.3,
    "energy": 0.2
  },
  "schedulers": ["FCFS", "SJF", "RR", "Priority", "DQN", "PPO"]
}
```

**Response:**
```json
{
  "success": true,
  "results": {
    "FCFS": { "metrics": {...}, ... },
    "SJF": { "metrics": {...}, ... },
    "RR": { "metrics": {...}, ... },
    "Priority": { "metrics": {...}, ... },
    "DQN": { "metrics": {...}, ... },
    "PPO": { "metrics": {...}, ... }
  },
  "trace_index": 0
}
```

---

### 7. Generate New Traces

**POST** `/api/generate-traces`

Generate new job traces.

**Request Body:**
```json
{
  "num_traces": 50
}
```

**Response:**
```json
{
  "success": true,
  "message": "Generated 50 job traces",
  "count": 50
}
```

---

## Error Responses

All endpoints may return error responses:

```json
{
  "success": false,
  "error": "Error message here"
}
```

**Status Codes:**
- `200` - Success
- `400` - Bad Request (invalid parameters)
- `404` - Not Found
- `500` - Internal Server Error

---

## Rate Limiting

No rate limiting currently implemented for local development.

---

## CORS

CORS is enabled for:
- `http://localhost:3000`
- `http://127.0.0.1:3000`

---

## Examples

### Using cURL

**Train Model:**
```bash
curl -X POST http://localhost:5000/api/train \
  -H "Content-Type: application/json" \
  -d '{"num_episodes": 30, "policy_weights": {"performance": 0.5, "fairness": 0.3, "energy": 0.2}}'
```

**Run Simulation:**
```bash
curl -X POST http://localhost:5000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{"scheduler_type": "DQN", "trace_index": 0, "quantum": 5}'
```

### Using Python

```python
import requests

# Train model
response = requests.post('http://localhost:5000/api/train', json={
    'num_episodes': 30,
    'policy_weights': {'performance': 0.5, 'fairness': 0.3, 'energy': 0.2}
})
print(response.json())

# Run simulation
response = requests.post('http://localhost:5000/api/simulate', json={
    'scheduler_type': 'DQN',
    'trace_index': 0
})
print(response.json())
```

### Using JavaScript/Axios

```javascript
import axios from 'axios';

// Train model
const trainResponse = await axios.post('http://localhost:5000/api/train', {
  num_episodes: 30,
  policy_weights: { performance: 0.5, fairness: 0.3, energy: 0.2 }
});

// Run simulation
const simResponse = await axios.post('http://localhost:5000/api/simulate', {
  scheduler_type: 'DQN',
  trace_index: 0
});
```