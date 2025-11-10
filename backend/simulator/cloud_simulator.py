"""
Cloud Job Scheduling Simulator
Main simulation engine with discrete time steps
"""

import copy
from typing import List, Dict, Optional
from models.job import Job
from models.resource_model import CloudResourceModel, MultiQueue


class CloudSimulator:
    """
    Discrete-time cloud job scheduling simulator.
    Manages job lifecycle, resource allocation, and metrics collection.
    """

    def __init__(self, total_cpu=100, total_memory=1000, max_time=500):
        """
        Initialize simulator.

        Args:
            total_cpu (int): Total CPU units
            total_memory (int): Total memory units
            max_time (int): Maximum simulation time
        """
        self.resources = CloudResourceModel(total_cpu, total_memory)
        self.max_time = max_time

        # Job queues
        self.ready_queue = []
        self.running_jobs = []
        self.completed_jobs = []
        self.all_jobs = []

        # Multi-queue system
        self.multi_queue = MultiQueue()

        # Simulation state
        self.current_time = 0
        self.timeline = []

        # Round Robin specific
        self.rr_counter = 0
        self.quantum = 5

    def reset(self):
        """Reset simulator to initial state."""
        self.resources.reset()
        self.ready_queue = []
        self.running_jobs = []
        self.completed_jobs = []
        # DON'T clear all_jobs - we need them for simulation!
        self.multi_queue = MultiQueue()
        self.current_time = 0
        self.timeline = []
        self.rr_counter = 0

    def load_jobs(self, job_specs):
        """
        Load jobs from specifications.

        Args:
            job_specs (List[dict] or List[Job]): List of job dictionaries or Job objects
        """
        self.all_jobs = []
        for spec in job_specs:
            if isinstance(spec, dict):
                self.all_jobs.append(Job.from_dict(spec))
            else:
                # Already a Job object
                self.all_jobs.append(spec)

    def run_simulation(self, scheduler, quantum=5):
        """
        Run complete simulation with given scheduler.

        Args:
            scheduler: Scheduler instance with select_job method
            quantum (int): Time quantum for Round Robin

        Returns:
            dict: Simulation results with metrics and timeline
        """
        self.quantum = quantum

        # Reset everything EXCEPT all_jobs
        self.resources.reset()
        self.ready_queue = []
        self.running_jobs = []
        self.completed_jobs = []
        self.multi_queue = MultiQueue()
        self.current_time = 0
        self.timeline = []
        self.rr_counter = 0

        # Make deep copy of jobs to avoid modifying originals
        import copy
        jobs_to_schedule = [copy.deepcopy(job) for job in self.all_jobs]

        # CRITICAL FIX: If no jobs loaded, return empty result
        if not jobs_to_schedule:
            return {
                "completed_jobs": [],
                "metrics": {
                    "avgWaitingTime": 0,
                    "avgTurnaroundTime": 0,
                    "avgResponseTime": 0,
                    "throughput": 0,
                    "fairness": 0,
                    "energyConsumption": 0,
                    "cpuUtilization": 0,
                    "memoryUtilization": 0,
                },
                "timeline": [],
                "simulation_time": 0,
            }

        remaining_jobs = sorted(jobs_to_schedule, key=lambda j: j.arrival_time)

        while (
            len(self.completed_jobs) < len(jobs_to_schedule)
            and self.current_time < self.max_time
        ):
            # Step 1: Add arriving jobs to ready queue
            self._process_arrivals(remaining_jobs)

            # Step 2: Update running jobs
            self._update_running_jobs()

            # Step 3: Handle Round Robin preemption
            if scheduler.name == "RR":
                self._handle_round_robin_preemption()

            # Step 4: Update waiting times
            self._update_waiting_times()

            # Step 5: Apply aging mechanism (every 10 time units)
            if self.current_time % 10 == 0:
                self._apply_aging()

            # Step 6: Schedule new job if resources available
            if len(self.running_jobs) == 0 and len(self.ready_queue) > 0:
                self._schedule_next_job(scheduler)

            # Step 7: Update energy consumption
            self.resources.update_energy()

            # Step 8: Record timeline snapshot
            self._record_timeline()

            # Advance time
            self.current_time += 1

        # Calculate final metrics
        metrics = self._calculate_metrics()

        return {
            "completed_jobs": [job.to_dict() for job in self.completed_jobs],
            "metrics": metrics,
            "timeline": self.timeline,
            "simulation_time": self.current_time,
        }

    def _process_arrivals(self, remaining_jobs: List[Job]):
        """Add jobs that have arrived to ready queue."""
        arrived = [j for j in remaining_jobs if j.arrival_time == self.current_time]
        for job in arrived:
            self.ready_queue.append(job)
            self.multi_queue.add_job(job)
            remaining_jobs.remove(job)

    def _update_running_jobs(self):
        """Update running jobs and complete finished ones."""
        completed_this_step = []

        for job in self.running_jobs:
            # Execute one time unit
            is_completed = job.execute_time_slice(1)

            if is_completed:
                job.mark_completed(self.current_time)
                self.completed_jobs.append(job)
                self.resources.release(job)
                completed_this_step.append(job)

        # Remove completed jobs from running list
        for job in completed_this_step:
            self.running_jobs.remove(job)

    def _handle_round_robin_preemption(self):
        """Handle Round Robin time quantum preemption."""
        self.rr_counter += 1

        if self.rr_counter >= self.quantum and len(self.running_jobs) > 0:
            # Preempt current job
            job = self.running_jobs.pop(0)
            self.resources.release(job)
            self.ready_queue.append(job)
            self.rr_counter = 0

    def _update_waiting_times(self):
        """Increment waiting time for all jobs in ready queue."""
        for job in self.ready_queue:
            job.increment_waiting_time()

    def _apply_aging(self):
        """Apply aging mechanism to prevent starvation."""
        self.multi_queue.apply_aging()

        # Update priorities in ready queue based on multi-queue promotions
        for job in self.ready_queue:
            if job.should_age_promotion():
                job.promote_priority()

    def _schedule_next_job(self, scheduler):
        """
        Select and schedule next job using provided scheduler.

        Args:
            scheduler: Scheduler with select_job method
        """
        # Get scheduler-specific queue if using multi-queue
        if scheduler.name == "PPO":
            queue_to_use = self.multi_queue.select_queue()
        else:
            queue_to_use = self.ready_queue

        # Select job based on scheduler type
        if hasattr(scheduler, "select_job"):
            # Check if scheduler needs additional context (DQN)
            if scheduler.name == "DQN":
                selected_job = scheduler.select_job(
                    self.ready_queue, self.resources, self.completed_jobs
                )
            else:
                selected_job = scheduler.select_job(queue_to_use)
        else:
            selected_job = None

        # Try to allocate resources
        if selected_job and self.resources.can_allocate(selected_job):
            selected_job.mark_started(self.current_time)
            self.resources.allocate(selected_job)
            self.running_jobs.append(selected_job)

            # Remove from queues
            if selected_job in self.ready_queue:
                self.ready_queue.remove(selected_job)
            self.multi_queue.remove_job(selected_job)

            # Reset RR counter
            if scheduler.name == "RR":
                self.rr_counter = 0

    def _record_timeline(self):
        """Record current state for timeline visualization."""
        utilization = self.resources.get_utilization()

        self.timeline.append(
            {
                "time": self.current_time,
                "readyQueue": len(self.ready_queue),
                "running": len(self.running_jobs),
                "completed": len(self.completed_jobs),
                "cpuUtil": utilization["cpu_utilization"],
                "memUtil": utilization["memory_utilization"],
                "energy": round(self.resources.energy_consumption, 2),
                "queueLevels": {
                    "high": len(self.multi_queue.high),
                    "medium": len(self.multi_queue.medium),
                    "low": len(self.multi_queue.low),
                },
            }
        )

    def _calculate_metrics(self) -> Dict:
        """
        Calculate performance metrics from completed jobs.

        Returns:
            dict: Performance metrics
        """
        if not self.completed_jobs:
            return {
                "avgWaitingTime": 0,
                "avgTurnaroundTime": 0,
                "avgResponseTime": 0,
                "throughput": 0,
                "fairness": 0,
                "energyConsumption": 0,
                "cpuUtilization": 0,
                "memoryUtilization": 0,
            }

        # Basic metrics
        avg_waiting = sum(j.waiting_time for j in self.completed_jobs) / len(
            self.completed_jobs
        )
        avg_turnaround = sum(j.turnaround_time for j in self.completed_jobs) / len(
            self.completed_jobs
        )

        response_times = [
            j.response_time for j in self.completed_jobs if j.response_time is not None
        ]
        avg_response = sum(response_times) / len(response_times) if response_times else 0

        throughput = (
            len(self.completed_jobs) / self.current_time if self.current_time > 0 else 0
        )

        # Fairness (inverse of coefficient of variation)
        wait_times = [j.waiting_time for j in self.completed_jobs]
        if len(wait_times) > 1:
            import numpy as np

            mean_wait = np.mean(wait_times)
            std_wait = np.std(wait_times)
            cv = std_wait / mean_wait if mean_wait > 0 else 0
            fairness = 1.0 / (1.0 + cv)
        else:
            fairness = 1.0

        # Resource utilization (average over time)
        if self.timeline:
            avg_cpu_util = sum(t["cpuUtil"] for t in self.timeline) / len(self.timeline)
            avg_mem_util = sum(t["memUtil"] for t in self.timeline) / len(self.timeline)
        else:
            avg_cpu_util = 0
            avg_mem_util = 0

        return {
            "avgWaitingTime": round(avg_waiting, 2),
            "avgTurnaroundTime": round(avg_turnaround, 2),
            "avgResponseTime": round(avg_response, 2),
            "throughput": round(throughput, 4),
            "fairness": round(fairness, 3),
            "energyConsumption": round(self.resources.total_energy_consumed, 2),
            "cpuUtilization": round(avg_cpu_util, 2),
            "memoryUtilization": round(avg_mem_util, 2),
            "completedJobs": len(self.completed_jobs),
            "totalJobs": len(self.all_jobs),
        }

    def get_state_snapshot(self) -> Dict:
        """
        Get current state snapshot.

        Returns:
            dict: Current simulator state
        """
        return {
            "current_time": self.current_time,
            "ready_queue_size": len(self.ready_queue),
            "running_jobs": len(self.running_jobs),
            "completed_jobs": len(self.completed_jobs),
            "resources": self.resources.to_dict(),
            "multi_queue": self.multi_queue.to_dict(),
        }
