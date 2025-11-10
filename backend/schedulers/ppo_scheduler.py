"""
PPO-Inspired Heuristic Scheduler
Uses scoring heuristic without neural networks
"""

from typing import List, Optional
from models.job import Job


class PPOScheduler:
    """
    PPO-inspired heuristic scheduler.
    Uses priority boost, waiting time penalty, and efficiency scores.
    No neural network - pure heuristic approach.
    """
    
    def __init__(self):
        self.name = "PPO"
        
        # Scoring weights
        self.priority_weight = 10.0
        self.waiting_weight = 2.0
        self.efficiency_weight = 1.0
        self.duration_weight = 0.5
        
    def calculate_job_score(self, job: Job) -> float:
        """
        Calculate priority score for a job.
        
        Score components:
        1. Priority boost: Higher priority = higher score
        2. Waiting time penalty: Longer wait = higher score (prevent starvation)
        3. Efficiency score: IO jobs prioritized over CPU jobs
        4. Duration penalty: Shorter jobs slightly preferred
        
        Args:
            job (Job): Job to score
            
        Returns:
            float: Priority score
        """
        # 1. Priority boost
        priority_boost = job.priority * self.priority_weight
        
        # 2. Waiting time penalty (increases score as job waits)
        waiting_penalty = job.waiting_time * self.waiting_weight
        
        # 3. Efficiency score based on job type
        if job.type == 'IO':
            # IO jobs finish quickly, prioritize them
            efficiency_score = 15.0 * self.efficiency_weight
        elif job.type == 'Mixed':
            efficiency_score = 10.0 * self.efficiency_weight
        else:  # CPU
            efficiency_score = 5.0 * self.efficiency_weight
        
        # 4. Duration penalty (prefer shorter jobs)
        duration_penalty = -job.remaining_time * self.duration_weight
        
        # Total score
        total_score = (priority_boost + 
                      waiting_penalty + 
                      efficiency_score + 
                      duration_penalty)
        
        return total_score
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """
        Select job with highest score from ready queue.
        
        Args:
            ready_queue (List[Job]): Jobs ready to execute
            
        Returns:
            Job or None: Selected job
        """
        if not ready_queue:
            return None
        
        # Calculate scores for all jobs
        job_scores = [(job, self.calculate_job_score(job)) for job in ready_queue]
        
        # Select job with maximum score
        best_job, best_score = max(job_scores, key=lambda x: x[1])
        
        return best_job
    
    def explain_decision(self, ready_queue: List[Job], selected_job: Job) -> dict:
        """
        Provide explanation for scheduling decision.
        
        Args:
            ready_queue (List[Job]): Current ready queue
            selected_job (Job): Job that was selected
            
        Returns:
            dict: Explanation with scores and reasoning
        """
        all_scores = []
        for job in ready_queue:
            score = self.calculate_job_score(job)
            all_scores.append({
                'job_id': job.id,
                'job_type': job.type,
                'priority': job.priority,
                'waiting_time': job.waiting_time,
                'remaining_time': job.remaining_time,
                'total_score': round(score, 2),
                'components': {
                    'priority_boost': job.priority * self.priority_weight,
                    'waiting_penalty': job.waiting_time * self.waiting_weight,
                    'efficiency': self._get_efficiency_score(job.type),
                    'duration_penalty': -job.remaining_time * self.duration_weight
                }
            })
        
        return {
            'selected_job': selected_job.to_dict(),
            'selected_score': self.calculate_job_score(selected_job),
            'all_scores': all_scores,
            'weights': {
                'priority': self.priority_weight,
                'waiting': self.waiting_weight,
                'efficiency': self.efficiency_weight,
                'duration': self.duration_weight
            }
        }
    
    def _get_efficiency_score(self, job_type: str) -> float:
        """Get efficiency score for job type."""
        if job_type == 'IO':
            return 15.0 * self.efficiency_weight
        elif job_type == 'Mixed':
            return 10.0 * self.efficiency_weight
        else:
            return 5.0 * self.efficiency_weight
    
    def update_weights(self, priority=None, waiting=None, efficiency=None, duration=None):
        """
        Update scoring weights dynamically.
        
        Args:
            priority (float): Weight for priority component
            waiting (float): Weight for waiting time component
            efficiency (float): Weight for efficiency component
            duration (float): Weight for duration component
        """
        if priority is not None:
            self.priority_weight = priority
        if waiting is not None:
            self.waiting_weight = waiting
        if efficiency is not None:
            self.efficiency_weight = efficiency
        if duration is not None:
            self.duration_weight = duration
    
    def get_queue_statistics(self, ready_queue: List[Job]) -> dict:
        """
        Get statistics about ready queue.
        
        Args:
            ready_queue (List[Job]): Current ready queue
            
        Returns:
            dict: Queue statistics
        """
        if not ready_queue:
            return {
                'size': 0,
                'avg_waiting_time': 0,
                'avg_priority': 0,
                'job_type_counts': {'CPU': 0, 'IO': 0, 'Mixed': 0}
            }
        
        avg_wait = sum(j.waiting_time for j in ready_queue) / len(ready_queue)
        avg_priority = sum(j.priority for j in ready_queue) / len(ready_queue)
        
        type_counts = {
            'CPU': sum(1 for j in ready_queue if j.type == 'CPU'),
            'IO': sum(1 for j in ready_queue if j.type == 'IO'),
            'Mixed': sum(1 for j in ready_queue if j.type == 'Mixed')
        }
        
        return {
            'size': len(ready_queue),
            'avg_waiting_time': round(avg_wait, 2),
            'avg_priority': round(avg_priority, 2),
            'job_type_counts': type_counts
        }