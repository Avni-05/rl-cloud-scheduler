"""
Offline DQN Training Script
Train Deep Q-Network on generated job traces
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dqn_agent import DQNAgent
from models.job import Job
from models.resource_model import CloudResourceModel
from simulator.job_generator import JobGenerator
from config import Config


class DQNTrainer:
    """
    Trainer for DQN agent using offline learning on job traces.
    """
    
    def __init__(self, config=None):
        """
        Initialize trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        
        # Initialize DQN agent
        self.agent = DQNAgent(
            state_size=self.config.STATE_SIZE,
            action_size=self.config.ACTION_SIZE,
            learning_rate=self.config.LEARNING_RATE,
            gamma=self.config.GAMMA,
            epsilon_start=self.config.EPSILON_START,
            epsilon_end=self.config.EPSILON_END,
            epsilon_decay=self.config.EPSILON_DECAY,
            buffer_size=self.config.REPLAY_BUFFER_SIZE,
            batch_size=self.config.BATCH_SIZE
        )
        
        # Training statistics
        self.episode_rewards = []
        self.episode_losses = []
        self.episode_metrics = []
        
    def get_state_representation(self, ready_queue, resources, completed_jobs):
        """Convert system state to neural network input."""
        if not ready_queue:
            return np.zeros(self.config.STATE_SIZE, dtype=np.float32)
        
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
            queue_length, avg_wait_norm, cpu_avail, mem_avail,
            cpu_ratio, io_ratio, mixed_ratio, fairness
        ], dtype=np.float32)
        
        return state
    
    def calculate_reward(self, ready_queue, resources, completed_jobs, policy_weights):
        """Calculate reward for current state."""
        if ready_queue:
            avg_wait = sum(j.waiting_time for j in ready_queue) / len(ready_queue)
        else:
            avg_wait = 0
        
        if len(ready_queue) > 1:
            wait_times = [j.waiting_time for j in ready_queue]
            variance = np.var(wait_times)
            fairness_bonus = 100.0 / (1.0 + variance / 10.0)
        else:
            fairness_bonus = 100.0
        
        energy_cost = resources.energy_consumption * 0.1
        completion_reward = len(completed_jobs) * 2
        
        reward = (
            -avg_wait * policy_weights['performance'] +
            fairness_bonus * policy_weights['fairness'] -
            energy_cost * policy_weights['energy'] +
            completion_reward * policy_weights['performance']
        )
        
        return reward
    
    def train_episode(self, job_trace, policy_weights):
        """
        Train on a single episode (job trace).
        
        Args:
            job_trace (list): List of job specifications
            policy_weights (dict): Policy weights for reward
            
        Returns:
            dict: Episode statistics
        """
        resources = CloudResourceModel(
            total_cpu=self.config.TOTAL_CPU,
            total_memory=self.config.TOTAL_MEMORY
        )
        
        ready_queue = []
        completed_jobs = []
        running_job = None
        
        jobs = [Job.from_dict(spec) for spec in job_trace]
        remaining_jobs = sorted(jobs, key=lambda j: j.arrival_time)
        
        episode_reward = 0
        episode_loss = 0
        loss_count = 0
        current_time = 0
        
        while len(completed_jobs) < len(jobs) and current_time < self.config.MAX_SIMULATION_TIME:
            # Add arriving jobs
            arrived = [j for j in remaining_jobs if j.arrival_time == current_time]
            for job in arrived:
                ready_queue.append(job)
                remaining_jobs.remove(job)
            
            # Update running job
            if running_job:
                running_job.remaining_time -= 1
                if running_job.remaining_time <= 0:
                    running_job.completion_time = current_time
                    completed_jobs.append(running_job)
                    resources.release(running_job)
                    running_job = None
            
            # Update waiting times
            for job in ready_queue:
                job.waiting_time += 1
            
            # Schedule new job if needed
            if running_job is None and ready_queue:
                state = self.get_state_representation(ready_queue, resources, completed_jobs)
                
                # Limit to action space size
                num_jobs = min(len(ready_queue), self.agent.action_size)
                valid_actions = list(range(num_jobs))
                
                # Select action using epsilon-greedy
                action = self.agent.select_action(state, valid_actions, training=True)
                
                # Make sure action is valid
                if action < len(ready_queue):
                    selected_job = ready_queue[action]
                    
                    if resources.can_allocate(selected_job):
                        # Allocate and start job
                        resources.allocate(selected_job)
                        running_job = selected_job
                        ready_queue.remove(selected_job)
                        
                        if running_job.start_time is None:
                            running_job.start_time = current_time
                        
                        # Get next state and reward
                        next_state = self.get_state_representation(ready_queue, resources, completed_jobs)
                        reward = self.calculate_reward(ready_queue, resources, completed_jobs, policy_weights)
                        done = len(completed_jobs) == len(jobs)
                        
                        # Store transition
                        self.agent.store_transition(state, action, reward, next_state, done)
                        episode_reward += reward
                        
                        # Train if enough samples
                        if len(self.agent.memory) >= self.agent.batch_size:
                            loss = self.agent.train_step()
                            episode_loss += loss
                            loss_count += 1
            
            resources.update_energy()
            current_time += 1
        
        # Calculate metrics
        avg_loss = episode_loss / loss_count if loss_count > 0 else 0
        avg_wait = sum(j.waiting_time for j in completed_jobs) / len(completed_jobs) if completed_jobs else 0
        
        return {
            'reward': episode_reward,
            'loss': avg_loss,
            'avg_waiting_time': avg_wait,
            'completed_jobs': len(completed_jobs),
            'energy': resources.total_energy_consumed
        }
    
    def train(self, job_traces, num_episodes=None, policy_weights=None):
        """
        Train DQN on multiple job traces.
        
        Args:
            job_traces (list): List of job traces
            num_episodes (int): Number of episodes to train
            policy_weights (dict): Policy weights for reward
            
        Returns:
            dict: Training statistics
        """
        if policy_weights is None:
            policy_weights = {'performance': 0.5, 'fairness': 0.3, 'energy': 0.2}
        
        if num_episodes is None:
            num_episodes = len(job_traces)
        else:
            num_episodes = min(num_episodes, len(job_traces))
        
        print(f"\n{'='*60}")
        print(f"Starting DQN Training")
        print(f"{'='*60}")
        print(f"Episodes: {num_episodes}")
        print(f"State size: {self.config.STATE_SIZE}")
        print(f"Action size: {self.config.ACTION_SIZE}")
        print(f"Policy weights: {policy_weights}")
        print(f"{'='*60}\n")
        
        for episode in tqdm(range(num_episodes), desc="Training"):
            # Train on this episode
            stats = self.train_episode(job_traces[episode], policy_weights)
            
            self.episode_rewards.append(stats['reward'])
            self.episode_losses.append(stats['loss'])
            self.episode_metrics.append(stats)
            
            # Decay epsilon
            self.agent.decay_epsilon()
            
            # Update target network periodically
            if (episode + 1) % self.config.TARGET_UPDATE_FREQ == 0:
                self.agent.update_target_network()
            
            # Print progress
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_loss = np.mean(self.episode_losses[-10:])
                print(f"\nEpisode {episode + 1}/{num_episodes}")
                print(f"  Avg Reward: {avg_reward:.2f}")
                print(f"  Avg Loss: {avg_loss:.4f}")
                print(f"  Epsilon: {self.agent.epsilon:.4f}")
        
        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"{'='*60}\n")
        
        return {
            'episode_rewards': self.episode_rewards,
            'episode_losses': self.episode_losses,
            'episode_metrics': self.episode_metrics,
            'final_epsilon': self.agent.epsilon
        }
    
    def save_model(self, path=None):
        """Save trained model."""
        if path is None:
            path = self.config.MODEL_PATH
        self.agent.save_model(path)
    
    def plot_training_progress(self, save_path=None):
        """Plot training metrics."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].grid(True)
        
        # Losses
        axes[0, 1].plot(self.episode_losses)
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True)
        
        # Waiting Time
        wait_times = [m['avg_waiting_time'] for m in self.episode_metrics]
        axes[1, 0].plot(wait_times)
        axes[1, 0].set_title('Average Waiting Time')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Time Units')
        axes[1, 0].grid(True)
        
        # Energy
        energy = [m['energy'] for m in self.episode_metrics]
        axes[1, 1].plot(energy)
        axes[1, 1].set_title('Energy Consumption')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Energy (W)')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()


def main():
    """Main training function."""
    # Load job traces
    traces_path = Config.TRACES_PATH
    
    if os.path.exists(traces_path):
        print(f"Loading job traces from {traces_path}")
        with open(traces_path, 'r') as f:
            job_traces = json.load(f)
    else:
        print("Generating new job traces...")
        generator = JobGenerator()
        job_traces = generator.generate_multiple_traces(num_traces=50)
        generator.save_traces_to_file(job_traces, traces_path)
    
    # Initialize trainer
    trainer = DQNTrainer()
    
    # Train model
    policy_weights = {'performance': 0.5, 'fairness': 0.3, 'energy': 0.2}
    training_stats = trainer.train(job_traces, num_episodes=30, policy_weights=policy_weights)
    
    # Save model
    trainer.save_model()
    
    # Plot progress
    # trainer.plot_training_progress(save_path='training_progress.png')
    
    print("\nTraining complete! Model saved to:", Config.MODEL_PATH)


if __name__ == '__main__':
    main()