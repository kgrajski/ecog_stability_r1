"""
Learning Rate Scheduler Configurations for Classification - EXP1

Provides pre-configured scheduler options for easy experimentation.
Addresses observed learning instability in HG-C training dynamics.

Author: kag
Created: 2025-01-17
Based on: Analysis of epoch 55→60 performance degradation in HG-C experiments
"""


def get_current_lr_config():
    """
    Current learning rate scheduler configuration (baseline).
    Conservative plateau-based reduction with long patience.
    """
    return {
        "mode": "min", 
        "factor": 0.5, 
        "patience": 10, 
        "threshold": 0.0005, 
        "min_lr": 1e-07
    }


def get_aggressive_lr_config():
    """
    More aggressive learning rate scheduler configuration.
    Faster intervention with stronger reduction for better stability.
    """
    return {
        "mode": "min", 
        "factor": 0.3,      # Stronger reduction (0.5 → 0.3)
        "patience": 5,      # Earlier intervention (10 → 5 epochs)
        "threshold": 0.001,  # More sensitive (0.0005 → 0.001)
        "min_lr": 1e-06     # Higher minimum (1e-07 → 1e-06)
    }


def get_cosine_annealing_config(max_epochs=60):
    """
    Cosine annealing with warm restarts for smooth convergence.
    Addresses late-training instability with periodic reset.
    """
    return {
        "T_0": max_epochs // 3,      # Initial restart period (20 epochs for 60 total)
        "T_mult": 1,                 # Restart period multiplier
        "eta_min": 1e-06,            # Minimum learning rate
        "last_epoch": -1
    }


def get_step_lr_config():
    """
    Step-based learning rate decay for predictable reduction.
    Good for debugging and reproducible experiments.
    """
    return {
        "step_size": 15,        # Reduce every 15 epochs
        "gamma": 0.5,           # Multiply by 0.5
        "last_epoch": -1
    }


def get_multistep_lr_config():
    """
    Multi-step learning rate decay with predefined milestones.
    Targeted reductions at critical training phases.
    """
    return {
        "milestones": [20, 40, 55],  # Reduce at epochs 20, 40, 55
        "gamma": 0.3,                # Multiply by 0.3 at each milestone
        "last_epoch": -1
    }


def get_exponential_decay_config():
    """
    Exponential decay for gradual, continuous reduction.
    Smooth learning rate evolution.
    """
    return {
        "gamma": 0.95,      # Decay factor per epoch
        "last_epoch": -1
    }


# Recommended configurations based on training phase
RECOMMENDED_CONFIGS = {
    "exploration": get_current_lr_config,       # Current baseline for exploration
    "stability": get_aggressive_lr_config,     # For addressing late-training instability  
    "convergence": get_cosine_annealing_config, # For smooth final convergence
    "debugging": get_step_lr_config,           # For reproducible debugging
    "production": get_multistep_lr_config,     # For production runs with known milestones
}


def get_recommended_config(training_phase="stability"):
    """
    Get recommended learning rate configuration for specific training phase.
    
    Args:
        training_phase (str): One of "exploration", "stability", "convergence", 
                             "debugging", "production"
    
    Returns:
        dict: Learning rate scheduler configuration
    """
    if training_phase not in RECOMMENDED_CONFIGS:
        raise ValueError(f"Unknown training phase: {training_phase}. "
                        f"Available: {list(RECOMMENDED_CONFIGS.keys())}")
    
    return RECOMMENDED_CONFIGS[training_phase]()


def print_scheduler_comparison():
    """Print comparison of all available scheduler configurations."""
    print("=" * 80)
    print("📈 LEARNING RATE SCHEDULER CONFIGURATIONS (HG-C)")
    print("=" * 80)
    
    for phase, get_config in RECOMMENDED_CONFIGS.items():
        config = get_config()
        print(f"\n🔧 {phase.upper()}:")
        for key, value in config.items():
            print(f"   {key}: {value}")
    
    print(f"\n💡 Usage: lr_scheduler_config = get_recommended_config('stability')")
    print("=" * 80)
