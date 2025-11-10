"""
Configuration file for RL Cloud Scheduler
"""

import os

class Config:
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = True
    
    # CORS settings
    CORS_ORIGINS = ['http://localhost:3000', 'http://127.0.0.1:3000']
    
    # Model settings
    STATE_SIZE = 8
    ACTION_SIZE = 10  # Max queue size we'll consider
    HIDDEN_SIZE_1 = 128
    HIDDEN_SIZE_2 = 64
    LEARNING_RATE = 0.001
    GAMMA = 0.95
    EPSILON_START = 0.3
    EPSILON_END = 0.01
    EPSILON_DECAY = 0.995
    
    # Training settings
    NUM_EPISODES = 50
    MAX_STEPS_PER_EPISODE = 500
    BATCH_SIZE = 32
    REPLAY_BUFFER_SIZE = 10000
    TARGET_UPDATE_FREQ = 10
    
    # Simulation settings
    TOTAL_CPU = 100
    TOTAL_MEMORY = 1000
    MAX_SIMULATION_TIME = 500
    
    # Job generation settings
    MIN_JOBS_PER_TRACE = 20
    MAX_JOBS_PER_TRACE = 40
    JOB_TYPES = ['CPU', 'IO', 'Mixed']
    
    # Paths
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODEL_DIR = os.path.join(BASE_DIR, 'saved_models')
    
    # Ensure directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Model save path
    MODEL_PATH = os.path.join(MODEL_DIR, 'dqn_model.pth')
    TRACES_PATH = os.path.join(DATA_DIR, 'job_traces.json')


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
    # Add production-specific settings


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}