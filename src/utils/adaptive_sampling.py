"""
Adaptive Electrode Sampling for Combinatorial Disconnection Experiments

This module provides intelligent sampling strategies for random electrode disconnection
experiments that respect the underlying combinatorial structure of the problem.

Author: Claude/Kamil
Date: 2025-02-01
"""

import numpy as np
from math import comb
from typing import Dict, List


class AdaptiveElectrodeSampler:
    """
    Intelligent sampling for combinatorial electrode disconnection experiments.
    
    Provides optimal sample sizes based on combinatorial space size, avoiding
    both undersampling (small k) and computational waste (large k).
    """
    
    def __init__(self, total_electrodes: int = 64, max_budget: int = 200, min_samples: int = 30):
        """
        Initialize adaptive sampler.
        
        Args:
            total_electrodes: Total electrodes in grid (64 for ventral, 128 for full)
            max_budget: Maximum samples per electrode count (computational cap)
            min_samples: Minimum samples for statistical validity
        """
        self.total_electrodes = total_electrodes
        self.max_budget = max_budget
        self.min_samples = min_samples
    
    def calculate_optimal_samples(self, k: int) -> int:
        """
        Calculate optimal number of samples for k electrodes disconnected.
        
        Strategy:
        - k=0, k=total: Only 1 combination possible → 1 sample
        - Small combinatorial space (≤30): Go exhaustive  
        - Medium space (31-100): High coverage (80%+)
        - Large space (>100): Adaptive scaling with logarithmic law
        
        Args:
            k: Number of electrodes to disconnect
            
        Returns:
            Optimal number of random samples for this k
        """
        if k < 0 or k > self.total_electrodes:
            raise ValueError(f"k must be between 0 and {self.total_electrodes}")
            
        # Calculate total combinations possible
        total_combinations = comb(self.total_electrodes, k)
        
        if k == 0 or k == self.total_electrodes:
            # Special cases: only 1 combination possible
            return 1
        elif total_combinations <= self.min_samples:
            # Small combinatorial space: go exhaustive or near-exhaustive
            return min(total_combinations, self.max_budget)
        elif total_combinations <= 100:
            # Small-medium space: high coverage (80%+)
            coverage_target = 0.8
            optimal = min(int(coverage_target * total_combinations), self.max_budget)
            return max(optimal, self.min_samples)
        else:
            # Large space: adaptive scaling with logarithmic law
            # Based on central limit theorem convergence needs
            log_factor = np.log10(max(total_combinations, 10))  # Avoid log(0)
            optimal = min(int(self.min_samples + 20 * log_factor), self.max_budget)
            return max(optimal, self.min_samples)
    
    def get_sampling_plan(self, electrode_counts: List[int]) -> Dict[int, int]:
        """
        Generate complete sampling plan for all electrode counts.
        
        Args:
            electrode_counts: List of electrode counts to test
            
        Returns:
            Dictionary mapping electrode_count → optimal_samples
        """
        sampling_plan = {}
        for k in electrode_counts:
            sampling_plan[k] = self.calculate_optimal_samples(k)
        return sampling_plan
    
    def generate_sampling_summary(self, electrode_counts: List[int]) -> str:
        """
        Generate human-readable summary of sampling plan.
        
        Args:
            electrode_counts: List of electrode counts to test
            
        Returns:
            Formatted string summarizing the sampling strategy
        """
        sampling_plan = self.get_sampling_plan(electrode_counts)
        
        lines = []
        lines.append("📊 ADAPTIVE SAMPLING PLAN:")
        
        total_samples = 0
        for k in sorted(electrode_counts):
            n_samples = sampling_plan[k]
            total_combos = comb(self.total_electrodes, k)
            if total_combos > 0:
                coverage = min(100.0, (n_samples / total_combos) * 100.0)
            else:
                coverage = 100.0
                
            lines.append(f"   k={k:2d}: {n_samples:3d} samples ({coverage:5.1f}% coverage, {total_combos:,} total combos)")
            total_samples += n_samples
            
        lines.append(f"   TOTAL: {total_samples:,} samples across {len(electrode_counts)} electrode counts")
        
        return "\n".join(lines)


def create_adaptive_sampler_for_constraint(electrode_grid_constraint: str, electrode_pool: List[int]) -> AdaptiveElectrodeSampler:
    """
    Factory function to create appropriate sampler for grid constraint.
    
    Args:
        electrode_grid_constraint: Grid constraint type
        electrode_pool: List of available electrodes for this constraint
        
    Returns:
        Configured AdaptiveElectrodeSampler instance
    """
    total_electrodes = len(electrode_pool)
    
    # Use consistent budget regardless of grid size
    max_budget = 200
    min_samples = 30
    
    return AdaptiveElectrodeSampler(
        total_electrodes=total_electrodes,
        max_budget=max_budget,
        min_samples=min_samples
    )