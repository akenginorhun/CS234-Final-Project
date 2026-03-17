"""Data pipeline for orchestrator training.

This module provides:
- ToolScale dataset loading (tool-calling trajectories)
- GeneralThought dataset loading (reasoning traces)
- Agent Data Collection loading (multi-step agent trajectories)
- Mixed dataset for combining multiple sources
- Telemetry caching for fast training
- Episode building for RL format
"""

from .toolscale_loader import ToolScaleDataset, ToolScaleSample, load_toolscale
from .generalthought_loader import GeneralThoughtDataset, GeneralThoughtSample, load_generalthought
from .agentdata_loader import AgentDataCollectionDataset, AgentDataSample, load_agentdata
from .mixed_dataset import MixedDataset, UnifiedSample, create_mixed_dataset
from .telemetry_cache import TelemetryCache, TelemetryProfile, hash_task
from .episode_builder import Episode, EpisodeBuilder, Action, Observation, EpisodeStep
from .sft_trace_generator import (
    SFTTrace,
    SFTTraceGroup,
    SFTTraceGenerator,
    generate_sft_dataset,
    get_default_tools,
)
from .trajectory_loader import PreGeneratedTrajectoryDataset, TrajectoryLoadSample, load_trajectories

__all__ = [
    # ToolScale dataset
    "ToolScaleDataset",
    "ToolScaleSample",
    "load_toolscale",
    # GeneralThought dataset
    "GeneralThoughtDataset",
    "GeneralThoughtSample",
    "load_generalthought",
    # Agent Data Collection dataset
    "AgentDataCollectionDataset",
    "AgentDataSample",
    "load_agentdata",
    # Pre-generated trajectory loader
    "PreGeneratedTrajectoryDataset",
    "TrajectoryLoadSample",
    "load_trajectories",
    # Mixed dataset
    "MixedDataset",
    "UnifiedSample",
    "create_mixed_dataset",
    # Telemetry caching
    "TelemetryCache",
    "TelemetryProfile",
    "hash_task",
    # Episode building
    "Episode",
    "EpisodeBuilder",
    "Action",
    "Observation",
    "EpisodeStep",
    # SFT trace generation
    "SFTTrace",
    "SFTTraceGroup",
    "SFTTraceGenerator",
    "generate_sft_dataset",
    "get_default_tools",
]
