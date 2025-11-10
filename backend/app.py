"""
Flask REST API for RL Cloud Scheduler
Provides endpoints for training, simulation, and comparison
"""

import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS

from config import Config
from models.dqn_agent import DQNAgent
from models.job import Job
from simulator.cloud_simulator import CloudSimulator
from simulator.job_generator import JobGenerator
from schedulers.baseline import get_scheduler
from schedulers.dqn_scheduler import DQNScheduler
from schedulers.ppo_scheduler import PPOScheduler
from training.train_dqn import DQNTrainer

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": Config.CORS_ORIGINS}})
app.config.from_object(Config)

# Global variables
dqn_agent = None
job_traces = []
trainer = None


def load_job_traces():
    """Load or generate job traces."""
    global job_traces
    
    if os.path.exists(Config.TRACES_PATH):
        with open(Config.TRACES_PATH, 'r') as f:
            job_traces = json.load(f)
        print(f"Loaded {len(job_traces)} job traces")
    else:
        print("Generating job traces...")
        generator = JobGenerator()
        job_traces = generator.generate_multiple_traces(num_traces=50)
        generator.save_traces_to_file(job_traces, Config.TRACES_PATH)
        print(f"Generated {len(job_traces)} job traces")


def initialize_dqn_agent():
    """Initialize or load DQN agent."""
    global dqn_agent
    
    dqn_agent = DQNAgent(
        state_size=Config.STATE_SIZE,
        action_size=Config.ACTION_SIZE,
        learning_rate=Config.LEARNING_RATE,
        gamma=Config.GAMMA,
        epsilon_start=Config.EPSILON_START,
        epsilon_end=Config.EPSILON_END,
        epsilon_decay=Config.EPSILON_DECAY
    )
    
    # Try to load existing model
    if os.path.exists(Config.MODEL_PATH):
        try:
            dqn_agent.load_model(Config.MODEL_PATH)
            dqn_agent.epsilon = 0.0  # No exploration in deployment
            print("Loaded pre-trained DQN model")
        except Exception as e:
            print(f"Could not load model: {e}")


@app.route('/')
def home():
    """Home endpoint."""
    return jsonify({
        'message': 'RL Cloud Scheduler API',
        'version': '1.0.0',
        'endpoints': [
            '/api/train',
            '/api/simulate',
            '/api/compare',
            '/api/job-traces',
            '/api/model-status'
        ]
    })


@app.route('/api/model-status', methods=['GET'])
def model_status():
    """Check if DQN model is trained."""
    global dqn_agent
    
    is_trained = dqn_agent is not None and os.path.exists(Config.MODEL_PATH)
    
    stats = {}
    if dqn_agent:
        stats = dqn_agent.get_stats()
    
    return jsonify({
        'is_trained': is_trained,
        'model_path': Config.MODEL_PATH,
        'stats': stats
    })


@app.route('/api/job-traces', methods=['GET'])
def get_job_traces():
    """Get all job traces."""
    return jsonify({
        'traces': job_traces,
        'count': len(job_traces)
    })


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train DQN model."""
    global dqn_agent, trainer
    
    data = request.json
    num_episodes = data.get('num_episodes', 30)
    policy_weights = data.get('policy_weights', {
        'performance': 0.5,
        'fairness': 0.3,
        'energy': 0.2
    })
    
    try:
        # Initialize trainer
        trainer = DQNTrainer()
        
        # Train
        training_stats = trainer.train(
            job_traces,
            num_episodes=num_episodes,
            policy_weights=policy_weights
        )
        
        # Save model
        trainer.save_model()
        
        # Update global agent
        dqn_agent = trainer.agent
        dqn_agent.epsilon = 0.0  # No exploration after training
        
        return jsonify({
            'success': True,
            'message': 'Training complete',
            'stats': {
                'final_epsilon': training_stats['final_epsilon'],
                'num_episodes': num_episodes,
                'avg_reward': float(sum(training_stats['episode_rewards']) / len(training_stats['episode_rewards']))
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/simulate', methods=['POST'])
def simulate():
    """Run simulation with specified scheduler."""
    data = request.json
    
    scheduler_type = data.get('scheduler_type', 'FCFS')
    trace_index = data.get('trace_index', 0)
    quantum = data.get('quantum', 5)
    policy_weights = data.get('policy_weights', {
        'performance': 0.5,
        'fairness': 0.3,
        'energy': 0.2
    })
    
    # Validate trace index
    if trace_index < 0 or trace_index >= len(job_traces):
        return jsonify({'error': 'Invalid trace index'}), 400
    
    try:
        # Get job trace
        jobs = job_traces[trace_index]
        
        # Create simulator
        simulator = CloudSimulator(
            total_cpu=Config.TOTAL_CPU,
            total_memory=Config.TOTAL_MEMORY,
            max_time=Config.MAX_SIMULATION_TIME
        )
        simulator.load_jobs(jobs)
        
        # Get scheduler
        if scheduler_type == 'DQN':
            if dqn_agent is None:
                return jsonify({'error': 'DQN model not trained'}), 400
            scheduler = DQNScheduler(dqn_agent, policy_weights)
        elif scheduler_type == 'PPO':
            scheduler = PPOScheduler()
        else:
            scheduler = get_scheduler(scheduler_type, quantum=quantum)
        
        # Run simulation
        results = simulator.run_simulation(scheduler, quantum=quantum)
        
        return jsonify({
            'success': True,
            'scheduler': scheduler_type,
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/compare', methods=['POST'])
def compare_schedulers():
    """Compare all schedulers on same job trace."""
    data = request.json
    
    trace_index = data.get('trace_index', 0)
    quantum = data.get('quantum', 5)
    policy_weights = data.get('policy_weights', {
        'performance': 0.5,
        'fairness': 0.3,
        'energy': 0.2
    })
    
    schedulers_to_compare = data.get('schedulers', [
        'FCFS', 'SJF', 'RR', 'Priority', 'DQN', 'PPO'
    ])
    
    # Validate trace index
    if trace_index < 0 or trace_index >= len(job_traces):
        return jsonify({'error': 'Invalid trace index'}), 400
    
    try:
        jobs = job_traces[trace_index]
        results = {}
        
        for scheduler_type in schedulers_to_compare:
            # Skip DQN if not trained
            if scheduler_type == 'DQN' and dqn_agent is None:
                continue
            
            # Create fresh simulator for each scheduler
            simulator = CloudSimulator(
                total_cpu=Config.TOTAL_CPU,
                total_memory=Config.TOTAL_MEMORY,
                max_time=Config.MAX_SIMULATION_TIME
            )
            simulator.load_jobs(jobs)
            
            # Get scheduler
            if scheduler_type == 'DQN':
                scheduler = DQNScheduler(dqn_agent, policy_weights)
            elif scheduler_type == 'PPO':
                scheduler = PPOScheduler()
            else:
                scheduler = get_scheduler(scheduler_type, quantum=quantum)
            
            # Run simulation
            result = simulator.run_simulation(scheduler, quantum=quantum)
            results[scheduler_type] = result
        
        return jsonify({
            'success': True,
            'results': results,
            'trace_index': trace_index
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/generate-traces', methods=['POST'])
def generate_traces():
    """Generate new job traces."""
    global job_traces
    
    data = request.json
    num_traces = data.get('num_traces', 50)
    
    try:
        generator = JobGenerator()
        job_traces = generator.generate_multiple_traces(num_traces=num_traces)
        generator.save_traces_to_file(job_traces, Config.TRACES_PATH)
        
        return jsonify({
            'success': True,
            'message': f'Generated {num_traces} job traces',
            'count': len(job_traces)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("="*60)
    print("RL Cloud Scheduler API Server")
    print("="*60)
    
    # Initialize
    load_job_traces()
    initialize_dqn_agent()
    
    print(f"\nJob traces: {len(job_traces)}")
    print(f"DQN model: {'Loaded' if dqn_agent and os.path.exists(Config.MODEL_PATH) else 'Not trained'}")
    print(f"\nStarting server on http://localhost:5000")
    print("="*60 + "\n")
    
    # Run app
    app.run(host='0.0.0.0', port=5000, debug=True)