"""
Job trace generation for training and testing
Generates reproducible job workloads with different characteristics
"""

import json
import random
import numpy as np
from models.job import Job


class JobGenerator:
    """
    Generates job traces for training and simulation.
    Creates diverse workloads with CPU, IO, and Mixed job types.
    """
    
    def __init__(self, seed=42):
        """
        Initialize job generator with seed for reproducibility.
        
        Args:
            seed (int): Random seed
        """
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
    
    def generate_single_job(self, job_id, max_arrival_time=50):
        """
        Generate a single job with random characteristics.
        
        Args:
            job_id (int): Unique job identifier
            max_arrival_time (int): Maximum arrival time
            
        Returns:
            dict: Job specification
        """
        # Randomly select job type
        job_type = random.choice(['CPU', 'IO', 'Mixed'])
        
        # Generate characteristics based on job type
        if job_type == 'CPU':
            # CPU-bound: Long duration, high CPU, moderate memory
            duration = random.randint(10, 50)
            cpu_demand = random.randint(20, 50)
            memory_demand = random.randint(50, 150)
        elif job_type == 'IO':
            # IO-bound: Short duration, low CPU, high memory
            duration = random.randint(3, 15)
            cpu_demand = random.randint(5, 20)
            memory_demand = random.randint(100, 300)
        else:  # Mixed
            # Balanced workload
            duration = random.randint(15, 35)
            cpu_demand = random.randint(15, 35)
            memory_demand = random.randint(80, 200)
        
        # Random arrival time and priority
        arrival_time = random.randint(0, max_arrival_time)
        priority = random.randint(1, 5)
        
        return {
            'id': job_id,
            'arrival_time': arrival_time,
            'duration': duration,
            'cpu_demand': cpu_demand,
            'memory_demand': memory_demand,
            'priority': priority,
            'type': job_type
        }
    
    def generate_trace(self, num_jobs=30, max_arrival_time=50):
        """
        Generate a single job trace (episode).
        
        Args:
            num_jobs (int): Number of jobs in trace
            max_arrival_time (int): Maximum arrival time
            
        Returns:
            list: List of job dictionaries sorted by arrival time
        """
        jobs = []
        for i in range(num_jobs):
            job = self.generate_single_job(i, max_arrival_time)
            jobs.append(job)
        
        # Sort by arrival time
        jobs.sort(key=lambda x: x['arrival_time'])
        
        # Reassign IDs after sorting
        for i, job in enumerate(jobs):
            job['id'] = i
        
        return jobs
    
    def generate_multiple_traces(self, num_traces=50, min_jobs=20, max_jobs=40):
        """
        Generate multiple job traces for training.
        
        Args:
            num_traces (int): Number of traces to generate
            min_jobs (int): Minimum jobs per trace
            max_jobs (int): Maximum jobs per trace
            
        Returns:
            list: List of job traces
        """
        traces = []
        for i in range(num_traces):
            num_jobs = random.randint(min_jobs, max_jobs)
            trace = self.generate_trace(num_jobs)
            traces.append(trace)
        
        return traces
    
    def generate_workload_pattern(self, pattern_type='balanced', num_jobs=30):
        """
        Generate job trace with specific workload pattern.
        
        Args:
            pattern_type (str): 'cpu_heavy', 'io_heavy', 'balanced', 'bursty'
            num_jobs (int): Number of jobs
            
        Returns:
            list: Job trace with specified pattern
        """
        jobs = []
        
        if pattern_type == 'cpu_heavy':
            # 70% CPU-bound jobs
            for i in range(num_jobs):
                if i < int(num_jobs * 0.7):
                    job_type = 'CPU'
                else:
                    job_type = random.choice(['IO', 'Mixed'])
                jobs.append(self._generate_typed_job(i, job_type))
        
        elif pattern_type == 'io_heavy':
            # 70% IO-bound jobs
            for i in range(num_jobs):
                if i < int(num_jobs * 0.7):
                    job_type = 'IO'
                else:
                    job_type = random.choice(['CPU', 'Mixed'])
                jobs.append(self._generate_typed_job(i, job_type))
        
        elif pattern_type == 'bursty':
            # Jobs arrive in bursts
            current_time = 0
            for i in range(num_jobs):
                job = self.generate_single_job(i, max_arrival_time=100)
                # Create bursts every 20 time units
                if i % 5 == 0:
                    current_time += random.randint(15, 25)
                else:
                    current_time += random.randint(0, 3)
                job['arrival_time'] = current_time
                jobs.append(job)
        
        else:  # balanced
            # Evenly distributed job types
            for i in range(num_jobs):
                job = self.generate_single_job(i)
                jobs.append(job)
        
        jobs.sort(key=lambda x: x['arrival_time'])
        return jobs
    
    def _generate_typed_job(self, job_id, job_type):
        """Generate job of specific type."""
        if job_type == 'CPU':
            duration = random.randint(10, 50)
            cpu_demand = random.randint(20, 50)
            memory_demand = random.randint(50, 150)
        elif job_type == 'IO':
            duration = random.randint(3, 15)
            cpu_demand = random.randint(5, 20)
            memory_demand = random.randint(100, 300)
        else:  # Mixed
            duration = random.randint(15, 35)
            cpu_demand = random.randint(15, 35)
            memory_demand = random.randint(80, 200)
        
        return {
            'id': job_id,
            'arrival_time': random.randint(0, 50),
            'duration': duration,
            'cpu_demand': cpu_demand,
            'memory_demand': memory_demand,
            'priority': random.randint(1, 5),
            'type': job_type
        }
    
    def save_traces_to_file(self, traces, filepath):
        """
        Save job traces to JSON file.
        
        Args:
            traces (list): List of job traces
            filepath (str): Path to save file
        """
        with open(filepath, 'w') as f:
            json.dump(traces, f, indent=2)
        print(f"Saved {len(traces)} traces to {filepath}")
    
    def load_traces_from_file(self, filepath):
        """
        Load job traces from JSON file.
        
        Args:
            filepath (str): Path to load from
            
        Returns:
            list: List of job traces
        """
        with open(filepath, 'r') as f:
            traces = json.load(f)
        print(f"Loaded {len(traces)} traces from {filepath}")
        return traces
    
    def get_trace_statistics(self, traces):
        """
        Calculate statistics about job traces.
        
        Args:
            traces (list): List of job traces
            
        Returns:
            dict: Statistics about traces
        """
        total_jobs = sum(len(trace) for trace in traces)
        avg_jobs = total_jobs / len(traces)
        
        all_jobs = [job for trace in traces for job in trace]
        
        cpu_jobs = sum(1 for job in all_jobs if job['type'] == 'CPU')
        io_jobs = sum(1 for job in all_jobs if job['type'] == 'IO')
        mixed_jobs = sum(1 for job in all_jobs if job['type'] == 'Mixed')
        
        avg_duration = np.mean([job['duration'] for job in all_jobs])
        avg_cpu = np.mean([job['cpu_demand'] for job in all_jobs])
        avg_memory = np.mean([job['memory_demand'] for job in all_jobs])
        
        return {
            'num_traces': len(traces),
            'total_jobs': total_jobs,
            'avg_jobs_per_trace': round(avg_jobs, 2),
            'job_type_distribution': {
                'CPU': cpu_jobs,
                'IO': io_jobs,
                'Mixed': mixed_jobs
            },
            'average_metrics': {
                'duration': round(avg_duration, 2),
                'cpu_demand': round(avg_cpu, 2),
                'memory_demand': round(avg_memory, 2)
            }
        }


def generate_job_traces(num_traces=50, output_file='data/job_traces.json'):
    """
    Convenience function to generate and save job traces.
    
    Args:
        num_traces (int): Number of traces to generate
        output_file (str): Output file path
    """
    generator = JobGenerator(seed=42)
    traces = generator.generate_multiple_traces(num_traces=num_traces)
    
    # Print statistics
    stats = generator.get_trace_statistics(traces)
    print("\n=== Job Trace Statistics ===")
    print(f"Number of traces: {stats['num_traces']}")
    print(f"Total jobs: {stats['total_jobs']}")
    print(f"Average jobs per trace: {stats['avg_jobs_per_trace']}")
    print(f"\nJob Type Distribution:")
    print(f"  CPU: {stats['job_type_distribution']['CPU']}")
    print(f"  IO: {stats['job_type_distribution']['IO']}")
    print(f"  Mixed: {stats['job_type_distribution']['Mixed']}")
    print(f"\nAverage Metrics:")
    print(f"  Duration: {stats['average_metrics']['duration']}")
    print(f"  CPU Demand: {stats['average_metrics']['cpu_demand']}")
    print(f"  Memory Demand: {stats['average_metrics']['memory_demand']}")
    
    generator.save_traces_to_file(traces, output_file)
    return traces


if __name__ == '__main__':
    # Generate training data
    traces = generate_job_traces(num_traces=50, output_file='data/job_traces.json')