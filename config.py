"""
Configuration dataclass for Carbon Forecaster.

Centralizes all settings for model training, data loading, and evaluation.
Allows easy parameter management and reproducibility.
"""

from dataclasses import dataclass, asdict
from typing import Optional, List
import json
import hashlib


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    ticker: str = 'KRBN'
    years: int = 5
    lookback: int = 60
    forecast_horizon: int = 30
    target_mode: str = 'price'  # 'price' or 'return'
    train_split: float = 0.70
    val_split: float = 0.15
    features: List[str] = None  # None = default (carbon, brent, ng)
    
    def __post_init__(self):
        if self.features is None:
            self.features = ['carbon', 'brent', 'ng']


@dataclass
class ModelConfig:
    """Neural network model configuration."""
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 15
    early_stopping_patience: int = 5
    seed: int = 42  # For reproducibility


@dataclass
class EvaluationConfig:
    """Evaluation and validation configuration."""
    walk_forward_folds: int = 5
    compare_baselines: bool = True
    baseline_types: List[str] = None
    mc_dropout_samples: int = 100
    uncertainty_percentiles: tuple = (10, 90)  # (lower, upper)
    
    def __post_init__(self):
        if self.baseline_types is None:
            self.baseline_types = ['naive', 'drift', 'ma']


@dataclass
class Config:
    """Master configuration combining all subsystems."""
    data: DataConfig = None
    model: ModelConfig = None
    evaluation: EvaluationConfig = None
    device: str = 'auto'  # 'cpu', 'cuda', or 'auto'
    verbose: bool = True
    
    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()
    
    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'data': asdict(self.data),
            'model': asdict(self.model),
            'evaluation': asdict(self.evaluation),
            'device': self.device,
            'verbose': self.verbose
        }
    
    def get_hash(self):
        """Generate hash of config for model caching.
        
        Returns:
            str: 8-character hex hash of config
        """
        config_str = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def save(self, path):
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, path):
        """Load config from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            evaluation=EvaluationConfig(**config_dict.get('evaluation', {})),
            device=config_dict.get('device', 'auto'),
            verbose=config_dict.get('verbose', True)
        )


# Default configuration
DEFAULT_CONFIG = Config()
