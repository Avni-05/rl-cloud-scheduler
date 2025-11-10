"""
Baseline Scheduling Algorithms
Implements FCFS, SJF, Round Robin, and Priority Scheduling
"""

from typing import List, Optional
from models.job import Job


class BaseScheduler:
    """Base class for all schedulers."""
    
    def __init__(self, name):
        self.name = name
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """
        Select next job to execute from ready queue.
        
        Args:
            ready_queue (List[Job]): List of jobs ready to execute
            
        Returns:
            Job or None: Selected job or None if queue is empty
        """
        raise NotImplementedError


class FCFSScheduler(BaseScheduler):
    """
    First-Come-First-Served (FCFS) Scheduler.
    Non-preemptive: Jobs execute in order of arrival.
    """
    
    def __init__(self):
        super().__init__("FCFS")
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """Select first job in queue (earliest arrival)."""
        if not ready_queue:
            return None
        
        # Return job with earliest arrival time
        return min(ready_queue, key=lambda j: j.arrival_time)


class SJFScheduler(BaseScheduler):
    """
    Shortest Job First (SJF) Scheduler.
    Non-preemptive: Selects job with shortest remaining time.
    """
    
    def __init__(self):
        super().__init__("SJF")
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """Select job with shortest remaining time."""
        if not ready_queue:
            return None
        
        # Return job with minimum remaining time
        return min(ready_queue, key=lambda j: j.remaining_time)


class RoundRobinScheduler(BaseScheduler):
    """
    Round Robin (RR) Scheduler.
    Preemptive: Each job gets a time quantum, then moves to back of queue.
    """
    
    def __init__(self, quantum=5):
        """
        Initialize Round Robin scheduler.
        
        Args:
            quantum (int): Time slice for each job
        """
        super().__init__("RR")
        self.quantum = quantum
        self.time_slice_remaining = 0
        self.current_job = None
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """
        Select next job using round-robin policy.
        Returns first job in queue (FCFS order within quantum).
        """
        if not ready_queue:
            return None
        
        # Simple FCFS within quantum - actual preemption handled by simulator
        return ready_queue[0]
    
    def should_preempt(self, current_time_slice) -> bool:
        """
        Check if current job should be preempted.
        
        Args:
            current_time_slice (int): Time current job has been running
            
        Returns:
            bool: True if job should be preempted
        """
        return current_time_slice >= self.quantum


class PriorityScheduler(BaseScheduler):
    """
    Priority Scheduler.
    Non-preemptive: Selects job with highest priority.
    Higher priority number = higher priority.
    """
    
    def __init__(self):
        super().__init__("Priority")
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """Select job with highest priority."""
        if not ready_queue:
            return None
        
        # Return job with maximum priority
        # If priorities are equal, use FCFS (earliest arrival)
        return max(ready_queue, key=lambda j: (j.priority, -j.arrival_time))


class MultiLevelQueueScheduler(BaseScheduler):
    """
    Multi-Level Queue Scheduler with aging.
    Uses three priority levels: HIGH, MEDIUM, LOW.
    Implements aging mechanism to prevent starvation.
    """
    
    def __init__(self):
        super().__init__("MultiQueue")
        self.aging_threshold_high = 15
        self.aging_threshold_medium = 20
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """
        Select job from highest priority non-empty queue.
        Within each queue, use FCFS.
        """
        if not ready_queue:
            return None
        
        # Separate jobs by queue level
        high_priority = [j for j in ready_queue if j.queue_level == 'HIGH']
        medium_priority = [j for j in ready_queue if j.queue_level == 'MEDIUM']
        low_priority = [j for j in ready_queue if j.queue_level == 'LOW']
        
        # Select from highest non-empty queue
        if high_priority:
            return min(high_priority, key=lambda j: j.arrival_time)
        elif medium_priority:
            return min(medium_priority, key=lambda j: j.arrival_time)
        elif low_priority:
            return min(low_priority, key=lambda j: j.arrival_time)
        
        return None


class SRTFScheduler(BaseScheduler):
    """
    Shortest Remaining Time First (SRTF) Scheduler.
    Preemptive version of SJF.
    """
    
    def __init__(self):
        super().__init__("SRTF")
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """Select job with shortest remaining time (preemptive)."""
        if not ready_queue:
            return None
        
        return min(ready_queue, key=lambda j: j.remaining_time)


class LotteryScheduler(BaseScheduler):
    """
    Lottery Scheduler.
    Probabilistic scheduler: Higher priority = more lottery tickets.
    """
    
    def __init__(self):
        super().__init__("Lottery")
        import random
        self.random = random.Random(42)  # Seeded for reproducibility
    
    def select_job(self, ready_queue: List[Job]) -> Optional[Job]:
        """Select job using lottery scheduling."""
        if not ready_queue:
            return None
        
        # Assign tickets based on priority
        tickets = []
        for job in ready_queue:
            num_tickets = job.priority * 10  # Higher priority = more tickets
            tickets.extend([job] * num_tickets)
        
        # Draw random ticket
        return self.random.choice(tickets)


def get_scheduler(scheduler_type: str, **kwargs):
    """
    Factory function to get scheduler instance.
    
    Args:
        scheduler_type (str): Type of scheduler ('FCFS', 'SJF', 'RR', 'Priority', etc.)
        **kwargs: Additional arguments for scheduler (e.g., quantum for RR)
        
    Returns:
        BaseScheduler: Scheduler instance
    """
    schedulers = {
        'FCFS': FCFSScheduler,
        'SJF': SJFScheduler,
        'RR': lambda: RoundRobinScheduler(kwargs.get('quantum', 5)),
        'PRIORITY': PriorityScheduler,  # ADD THIS LINE
        'Priority': PriorityScheduler,
        'MultiQueue': MultiLevelQueueScheduler,
        'SRTF': SRTFScheduler,
        'Lottery': LotteryScheduler
    }
    
    scheduler_type_upper = scheduler_type.upper()
    
    # Handle case-insensitive lookup
    if scheduler_type_upper == 'RR':
        return RoundRobinScheduler(kwargs.get('quantum', 5))
    elif scheduler_type_upper in ['PRIORITY', 'PRIORITY']:
        return PriorityScheduler()
    elif scheduler_type_upper == 'FCFS':
        return FCFSScheduler()
    elif scheduler_type_upper == 'SJF':
        return SJFScheduler()
    else:
        # Try original case
        if scheduler_type in schedulers:
            return schedulers[scheduler_type]() if scheduler_type != 'RR' else schedulers[scheduler_type]()
    
    raise ValueError(f"Unknown scheduler type: {scheduler_type}")


# Scheduler comparison utilities
def compare_schedulers(jobs, schedulers_to_test=None):
    """
    Compare multiple schedulers on the same job set.
    
    Args:
        jobs (list): List of jobs to schedule
        schedulers_to_test (list): List of scheduler names to test
        
    Returns:
        dict: Comparison results
    """
    if schedulers_to_test is None:
        schedulers_to_test = ['FCFS', 'SJF', 'RR', 'Priority']
    
    results = {}
    
    for scheduler_name in schedulers_to_test:
        scheduler = get_scheduler(scheduler_name)
        # Note: Actual simulation would happen here
        # This is just the scheduler logic
        results[scheduler_name] = {
            'name': scheduler.name,
            'type': scheduler_name
        }
    
    return results