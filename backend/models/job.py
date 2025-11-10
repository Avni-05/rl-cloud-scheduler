"""
Job class definition with all required properties
"""

class Job:
    """
    Represents a cloud computing job with resource requirements and scheduling metadata.
    
    Job Types:
    - CPU: Long CPU bursts, high CPU demand, lower memory
    - IO: Short bursts, low CPU demand, high memory (I/O bound)
    - Mixed: Balanced CPU and memory requirements
    """
    
    def __init__(self, job_id, arrival_time, duration, cpu_demand, 
                 memory_demand, priority, job_type):
        """
        Initialize a job with required properties.
        
        Args:
            job_id (int): Unique identifier
            arrival_time (int): Time step when job arrives
            duration (int): Total execution time required
            cpu_demand (int): CPU units required
            memory_demand (int): Memory units required
            priority (int): Priority level (1-5, higher is more important)
            job_type (str): 'CPU', 'IO', or 'Mixed'
        """
        self.id = job_id
        self.arrival_time = arrival_time
        self.duration = duration
        self.cpu_demand = cpu_demand
        self.memory_demand = memory_demand
        self.priority = priority
        self.type = job_type
        
        # Scheduling metadata (updated during simulation)
        self.waiting_time = 0
        self.remaining_time = duration
        self.start_time = None
        self.completion_time = None
        self.turnaround_time = 0
        self.response_time = None
        
        # Multi-queue tracking
        self.queue_level = self._get_initial_queue_level()
        self.time_in_queue = 0
        
    def _get_initial_queue_level(self):
        """Determine initial queue level based on priority."""
        if self.priority >= 4:
            return 'HIGH'
        elif self.priority >= 2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def increment_waiting_time(self):
        """Increment waiting time by one time step."""
        self.waiting_time += 1
        self.time_in_queue += 1
    
    def execute_time_slice(self, time_slice=1):
        """
        Execute the job for a given time slice.
        
        Args:
            time_slice (int): Number of time units to execute
            
        Returns:
            bool: True if job is completed, False otherwise
        """
        self.remaining_time -= time_slice
        return self.remaining_time <= 0
    
    def mark_started(self, current_time):
        """Mark job as started at current time."""
        if self.start_time is None:
            self.start_time = current_time
            self.response_time = current_time - self.arrival_time
    
    def mark_completed(self, current_time):
        """Mark job as completed at current time."""
        self.completion_time = current_time
        self.turnaround_time = current_time - self.arrival_time
    
    def should_age_promotion(self, threshold=20):
        """
        Check if job should be promoted due to aging.
        
        Args:
            threshold (int): Waiting time threshold for promotion
            
        Returns:
            bool: True if job should be promoted
        """
        return self.time_in_queue >= threshold
    
    def promote_priority(self):
        """Promote job priority (aging mechanism)."""
        if self.priority < 5:
            self.priority += 1
            self.time_in_queue = 0  # Reset aging counter
            
            # Update queue level
            if self.priority >= 4:
                self.queue_level = 'HIGH'
            elif self.priority >= 2:
                self.queue_level = 'MEDIUM'
    
    def to_dict(self):
        """Convert job to dictionary for JSON serialization."""
        return {
            'id': self.id,
            'arrival_time': self.arrival_time,
            'duration': self.duration,
            'cpu_demand': self.cpu_demand,
            'memory_demand': self.memory_demand,
            'priority': self.priority,
            'type': self.type,
            'waiting_time': self.waiting_time,
            'remaining_time': self.remaining_time,
            'start_time': self.start_time,
            'completion_time': self.completion_time,
            'turnaround_time': self.turnaround_time,
            'response_time': self.response_time,
            'queue_level': self.queue_level
        }
    
    @classmethod
    def from_dict(cls, data):
        """Create Job instance from dictionary."""
        job = cls(
            job_id=data['id'],
            arrival_time=data['arrival_time'],
            duration=data['duration'],
            cpu_demand=data['cpu_demand'],
            memory_demand=data['memory_demand'],
            priority=data['priority'],
            job_type=data['type']
        )
        
        # Restore metadata if present
        if 'waiting_time' in data:
            job.waiting_time = data['waiting_time']
        if 'remaining_time' in data:
            job.remaining_time = data['remaining_time']
        if 'start_time' in data:
            job.start_time = data['start_time']
        if 'completion_time' in data:
            job.completion_time = data['completion_time']
        if 'turnaround_time' in data:
            job.turnaround_time = data['turnaround_time']
            
        return job
    
    def __repr__(self):
        return (f"Job(id={self.id}, type={self.type}, priority={self.priority}, "
                f"duration={self.duration}, remaining={self.remaining_time})")
    
    def __str__(self):
        return f"Job {self.id} [{self.type}] P{self.priority}"