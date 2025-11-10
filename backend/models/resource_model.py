"""
Cloud Resource Model for tracking CPU, Memory, and Energy consumption
"""

class CloudResourceModel:
    """
    Manages cloud computing resources (CPU, Memory) and tracks energy consumption.
    """
    
    def __init__(self, total_cpu=100, total_memory=1000):
        """
        Initialize cloud resource model.
        
        Args:
            total_cpu (int): Total CPU units available
            total_memory (int): Total memory units available
        """
        self.total_cpu = total_cpu
        self.total_memory = total_memory
        self.available_cpu = total_cpu
        self.available_memory = total_memory
        self.energy_consumption = 0.0
        
        # Energy coefficients
        self.cpu_energy_factor = 0.5  # Watts per CPU unit
        self.memory_energy_factor = 0.1  # Watts per memory unit
        self.idle_power = 20.0  # Base power consumption
        
        # Tracking
        self.allocated_jobs = []
        self.total_energy_consumed = 0.0
        
    def can_allocate(self, job):
        """
        Check if resources are available to allocate job.
        
        Args:
            job: Job object to check
            
        Returns:
            bool: True if resources available, False otherwise
        """
        return (self.available_cpu >= job.cpu_demand and 
                self.available_memory >= job.memory_demand)
    
    def allocate(self, job):
        """
        Allocate resources to a job and track energy consumption.
        
        Args:
            job: Job object to allocate
            
        Returns:
            bool: True if allocation successful, False otherwise
        """
        if not self.can_allocate(job):
            return False
        
        self.available_cpu -= job.cpu_demand
        self.available_memory -= job.memory_demand
        self.allocated_jobs.append(job.id)
        
        # Calculate energy consumption for this allocation
        job_energy = (job.cpu_demand * self.cpu_energy_factor + 
                     job.memory_demand * self.memory_energy_factor)
        self.energy_consumption += job_energy
        self.total_energy_consumed += job_energy
        
        return True
    
    def release(self, job):
        """
        Release resources from a completed job.
        
        Args:
            job: Job object to release
        """
        self.available_cpu += job.cpu_demand
        self.available_memory += job.memory_demand
        
        if job.id in self.allocated_jobs:
            self.allocated_jobs.remove(job.id)
    
    def update_energy(self):
        """
        Update energy consumption for current time step.
        Includes idle power consumption.
        """
        # Add idle power for this time step
        self.energy_consumption += self.idle_power / 100  # Per time unit
        self.total_energy_consumed += self.idle_power / 100
    
    def get_utilization(self):
        """
        Get current resource utilization percentages.
        
        Returns:
            dict: CPU and memory utilization percentages
        """
        cpu_util = ((self.total_cpu - self.available_cpu) / self.total_cpu) * 100
        mem_util = ((self.total_memory - self.available_memory) / self.total_memory) * 100
        
        return {
            'cpu_utilization': round(cpu_util, 2),
            'memory_utilization': round(mem_util, 2)
        }
    
    def get_available_resources(self):
        """
        Get available resource amounts.
        
        Returns:
            dict: Available CPU and memory
        """
        return {
            'available_cpu': self.available_cpu,
            'available_memory': self.available_memory,
            'cpu_percentage': (self.available_cpu / self.total_cpu) * 100,
            'memory_percentage': (self.available_memory / self.total_memory) * 100
        }
    
    def get_energy_stats(self):
        """
        Get energy consumption statistics.
        
        Returns:
            dict: Energy consumption metrics
        """
        return {
            'current_energy': round(self.energy_consumption, 2),
            'total_energy': round(self.total_energy_consumed, 2),
            'average_power': round(self.total_energy_consumed / max(1, len(self.allocated_jobs)), 2)
        }
    
    def reset(self):
        """Reset resources to initial state."""
        self.available_cpu = self.total_cpu
        self.available_memory = self.total_memory
        self.energy_consumption = 0.0
        self.allocated_jobs = []
        # Don't reset total_energy_consumed as it tracks cumulative across simulations
    
    def to_dict(self):
        """Convert resource state to dictionary."""
        return {
            'total_cpu': self.total_cpu,
            'total_memory': self.total_memory,
            'available_cpu': self.available_cpu,
            'available_memory': self.available_memory,
            'energy_consumption': round(self.energy_consumption, 2),
            'total_energy_consumed': round(self.total_energy_consumed, 2),
            'utilization': self.get_utilization(),
            'allocated_jobs_count': len(self.allocated_jobs)
        }
    
    def __repr__(self):
        return (f"CloudResourceModel(CPU: {self.available_cpu}/{self.total_cpu}, "
                f"Memory: {self.available_memory}/{self.total_memory}, "
                f"Energy: {self.energy_consumption:.2f}W)")


class MultiQueue:
    """
    Multi-level priority queue system with aging mechanism.
    Manages three priority levels: HIGH, MEDIUM, LOW
    """
    
    def __init__(self):
        self.high = []
        self.medium = []
        self.low = []
        
    def add_job(self, job):
        """Add job to appropriate queue based on priority."""
        if job.priority >= 4:
            self.high.append(job)
        elif job.priority >= 2:
            self.medium.append(job)
        else:
            self.low.append(job)
    
    def remove_job(self, job):
        """Remove job from all queues."""
        self.high = [j for j in self.high if j.id != job.id]
        self.medium = [j for j in self.medium if j.id != job.id]
        self.low = [j for j in self.low if j.id != job.id]
    
    def get_all_jobs(self):
        """Get all jobs from all queues."""
        return self.high + self.medium + self.low
    
    def apply_aging(self, high_threshold=15, medium_threshold=20):
        """
        Apply aging mechanism to promote long-waiting jobs.
        
        Args:
            high_threshold (int): Wait time for medium->high promotion
            medium_threshold (int): Wait time for low->medium promotion
        """
        # Promote from low to medium
        to_promote_low = [j for j in self.low if j.should_age_promotion(medium_threshold)]
        for job in to_promote_low:
            job.promote_priority()
            self.low.remove(job)
            self.medium.append(job)
        
        # Promote from medium to high
        to_promote_medium = [j for j in self.medium if j.should_age_promotion(high_threshold)]
        for job in to_promote_medium:
            job.promote_priority()
            self.medium.remove(job)
            self.high.append(job)
    
    def select_queue(self):
        """Select highest priority non-empty queue."""
        if self.high:
            return self.high
        elif self.medium:
            return self.medium
        else:
            return self.low
    
    def is_empty(self):
        """Check if all queues are empty."""
        return len(self.high) == 0 and len(self.medium) == 0 and len(self.low) == 0
    
    def size(self):
        """Get total number of jobs in all queues."""
        return len(self.high) + len(self.medium) + len(self.low)
    
    def to_dict(self):
        """Convert queue state to dictionary."""
        return {
            'high': [j.to_dict() for j in self.high],
            'medium': [j.to_dict() for j in self.medium],
            'low': [j.to_dict() for j in self.low],
            'counts': {
                'high': len(self.high),
                'medium': len(self.medium),
                'low': len(self.low),
                'total': self.size()
            }
        }