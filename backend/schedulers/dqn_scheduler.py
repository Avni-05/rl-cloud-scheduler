"""
DQN-based Scheduler
Uses trained Deep Q-Network to make scheduling decisions
"""

import numpy as np
from typing import List, Optional
from models.job import Job
from models.dqn_agent import DQNAgent


class DQNScheduler:
    """
    Scheduler using Deep Q-Learning.
    Uses state representation and learned Q-values to select optimal job.
    """
    
    def __init__(self, agent: DQNAgent, policy_weights=None):
        """
        Initialize DQN scheduler.
        
        Args:
            agent (DQNAgent): Trained DQN agent
            policy_weights (dict): Weights for performance/fairness/energy
        """
        self.name = "DQN"
        self.agent = agent
        self.agent.set_training_mode(False)  # Evaluation mode
        
        # Policy weights for reward calculation
        if policy_weights is None:
            policy_weights = {'performance': 0.5, 'fairness': 0.3, 'energy': 0.2}
        self.policy_weights = policy_weights
    
    def get_state_representation(self, ready_queue: List[Job], resources, 
                                completed_jobs: List[Job]) -> np.ndarray:
        """
        Convert current system state to neural network input.
        
        State representation (8 dimensions):
        1. Queue length (normalized)
        2. Average waiting time (normalized)
        3. Available CPU (percentage)
        4. Available memory (percentage)
        5. CPU job ratio
        6. IO job ratio
        7. Mixed job ratio
        8. Fairness score
        """
        if not ready_queue:
            return np.zeros(8)
        
        queue_length = min(len(ready_queue) / 10.0, 1.0)
        
        avg_wait = sum(j.waiting_time for j in ready_queue) / len(ready_queue)
        avg_wait_norm = min(avg_wait / 50.0, 1.0)
        
        cpu_avail = resources.available_cpu / resources.total_cpu
        mem_avail = resources.available_memory / resources.total_memory
        
        cpu_jobs = sum(1 for j in ready_queue if j.type == 'CPU')
        io_jobs = sum(1 for j in ready_queue if j.type == 'IO')
        mixed_jobs = sum(1 for j in ready_queue if j.type == 'Mixed')
        total = len(ready_queue)
        
        cpu_ratio = cpu_jobs / total
        io_ratio = io_jobs / total
        mixed_ratio = mixed_jobs / total
        
        if len(ready_queue) > 1:
            wait_times = [j.waiting_time for j in ready_queue]
            variance = np.var(wait_times)
            fairness = 1.0 / (1.0 + variance / 100.0)
        else:
            fairness = 1.0
        
        state = np.array([
            queue_length,
            avg_wait_norm,
            cpu_avail,
            mem_avail,
            cpu_ratio,
            io_ratio,
            mixed_ratio,
            fairness
        ], dtype=np.float32)
        
        return state
    
    def select_job(self, ready_queue: List[Job], resources=None, 
                  completed_jobs=None) -> Optional[Job]:
        """
        Select job using DQN policy.
        
        Args:
            ready_queue (List[Job]): Jobs ready to execute
            resources: Cloud resource model
            completed_jobs (List[Job]): Completed jobs
            
        Returns:
            Job or None: Selected job
        """
        if not ready_queue:
            return None
        
        # Get state representation
        state = self.get_state_representation(ready_queue, resources, completed_jobs or [])
        
        # Get valid actions (limit to action size)
        num_jobs = min(len(ready_queue), self.agent.action_size)
        valid_actions = list(range(num_jobs))
        
        # Use agent to select action (no exploration in deployment)
        action_idx = self.agent.select_action(state, valid_actions, training=False)
        
        # Return selected job (make sure index is valid)
        if action_idx < len(ready_queue):
            return ready_queue[action_idx]
        else:
            return ready_queue[0]  # Fallback to first job