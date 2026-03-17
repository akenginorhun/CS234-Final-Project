"""Pre-generated trajectory dataset loader.

Loads trajectories from Arrow/HuggingFace datasets for SFT training.
Supports any trajectory dataset in the standard format (conversations, tool_calls, success, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Dict, Any

try:
    from datasets import load_from_disk, Dataset as HFDataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    HFDataset = None


@dataclass
class TrajectoryLoadSample:
    """Sample from a pre-generated trajectory dataset."""
    
    sample_id: str
    """Unique identifier"""
    
    conversations: List[Dict[str, str]]
    """Conversation history with roles and content"""
    
    tool_calls: List[Dict[str, Any]]
    """Tool call records with telemetry"""
    
    ground_truth: str
    """Expected answer"""
    
    final_answer: Optional[str]
    """Model's final answer"""
    
    success: bool
    """Whether the answer was correct"""
    
    # Aggregate metrics
    total_energy_joules: float = 0.0
    total_latency_seconds: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    num_turns: int = 0
    
    # Metadata
    source_dataset: str = ""
    source_task_id: str = ""
    category: Optional[str] = None
    teacher_model: str = ""
    tools_used: List[str] = None
    generation_timestamp: str = ""
    
    def __post_init__(self):
        if self.tools_used is None:
            self.tools_used = []


class PreGeneratedTrajectoryDataset:
    """Pre-generated trajectory dataset loader.
    
    Loads trajectories from Arrow/HuggingFace datasets.
    Compatible with the existing SFT training pipeline.
    
    Supports any dataset with the standard trajectory format:
    - conversations: List[Dict[str, str]] with role/content
    - tool_calls: List[Dict] with tool call records
    - success: bool indicating correctness
    - Aggregate metrics: energy, latency, cost, tokens, turns
    
    Example:
        # Load GPT OSS trajectories (successful only)
        dataset = PreGeneratedTrajectoryDataset(
            dataset_path="data/gpt-oss-trajectories/checkpoint/dataset",
            success_only=True,
        )
        
        # Load any Arrow dataset with limit
        dataset = PreGeneratedTrajectoryDataset(
            dataset_path="data/my-trajectories/checkpoint/dataset",
            limit=1000,
        )
        
        # Iterate
        for sample in dataset:
            print(sample.sample_id, sample.success)
    """
    
    def __init__(
        self,
        dataset_path: str = "data/gpt-oss-trajectories/checkpoint/dataset",
        success_only: bool = True,
        limit: Optional[int] = None,
        min_turns: int = 1,
        max_turns: Optional[int] = None,
        category_filter: Optional[str] = None,
    ):
        """Initialize trajectory dataset loader.
        
        Args:
            dataset_path: Path to the Arrow dataset directory
            success_only: Only include successful trajectories
            limit: Maximum number of samples to load
            min_turns: Minimum number of turns
            max_turns: Maximum number of turns
            category_filter: Filter by category (e.g., "math", "code")
        """
        if not HAS_DATASETS:
            raise ImportError(
                "datasets library required. Install with: uv pip install datasets"
            )
        
        self.dataset_path = Path(dataset_path)
        self.success_only = success_only
        self.limit = limit
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.category_filter = category_filter
        
        self._samples: List[GPTOSSSample] = []
        self._load_dataset()
    
    def _load_dataset(self):
        """Load dataset from disk with filters."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")
        
        print(f"Loading GPT OSS dataset from {self.dataset_path}...")
        hf_dataset = load_from_disk(str(self.dataset_path))
        
        print(f"Total samples in dataset: {len(hf_dataset)}")
        
        # Apply filters
        if self.success_only:
            hf_dataset = hf_dataset.filter(lambda x: x["success"] == True)
            print(f"After success filter: {len(hf_dataset)} samples")
        
        if self.min_turns > 1:
            hf_dataset = hf_dataset.filter(lambda x: x["num_turns"] >= self.min_turns)
            print(f"After min_turns filter: {len(hf_dataset)} samples")
        
        if self.max_turns is not None:
            hf_dataset = hf_dataset.filter(lambda x: x["num_turns"] <= self.max_turns)
            print(f"After max_turns filter: {len(hf_dataset)} samples")
        
        if self.category_filter:
            hf_dataset = hf_dataset.filter(
                lambda x: x.get("category") == self.category_filter
            )
            print(f"After category filter: {len(hf_dataset)} samples")
        
        # Apply limit
        if self.limit:
            hf_dataset = hf_dataset.select(range(min(self.limit, len(hf_dataset))))
            print(f"After limit: {len(hf_dataset)} samples")
        
        # Convert to TrajectoryLoadSample objects
        for item in hf_dataset:
            sample = TrajectoryLoadSample(
                sample_id=item["sample_id"],
                conversations=item["conversations"],
                tool_calls=item["tool_calls"],
                ground_truth=item["ground_truth"],
                final_answer=item.get("final_answer"),
                success=item["success"],
                total_energy_joules=item.get("total_energy_joules", 0.0),
                total_latency_seconds=item.get("total_latency_seconds", 0.0),
                total_cost_usd=item.get("total_cost_usd", 0.0),
                total_tokens=item.get("total_tokens", 0),
                num_turns=item.get("num_turns", 0),
                source_dataset=item.get("source_dataset", ""),
                source_task_id=item.get("source_task_id", ""),
                category=item.get("category"),
                teacher_model=item.get("teacher_model", ""),
                tools_used=item.get("tools_used", []),
                generation_timestamp=item.get("generation_timestamp", ""),
            )
            self._samples.append(sample)
        
        print(f"Loaded {len(self._samples)} trajectory samples")
        
        # Print statistics
        self._print_statistics()
    
    def _print_statistics(self):
        """Print dataset statistics."""
        if not self._samples:
            return
        
        num_success = sum(1 for s in self._samples if s.success)
        avg_turns = sum(s.num_turns for s in self._samples) / len(self._samples)
        avg_tokens = sum(s.total_tokens for s in self._samples) / len(self._samples)
        
        print(f"\nTrajectory Dataset Statistics:")
        print(f"  Total samples: {len(self._samples)}")
        print(f"  Successful: {num_success} ({num_success/len(self._samples)*100:.1f}%)")
        print(f"  Avg turns: {avg_turns:.1f}")
        print(f"  Avg tokens: {avg_tokens:.0f}")
        
        # Count tool usage
        tool_counts = {}
        for s in self._samples:
            for tool in s.tools_used:
                tool_counts[tool] = tool_counts.get(tool, 0) + 1
        
        if tool_counts:
            print(f"\n  Top 10 tools used:")
            for tool, count in sorted(tool_counts.items(), key=lambda x: -x[1])[:10]:
                print(f"    {tool}: {count}")
    
    def __len__(self) -> int:
        return len(self._samples)
    
    def __getitem__(self, idx: int) -> TrajectoryLoadSample:
        return self._samples[idx]
    
    def __iter__(self) -> Iterator[TrajectoryLoadSample]:
        return iter(self._samples)
    
    @property
    def samples(self) -> List[TrajectoryLoadSample]:
        """Get all samples."""
        return self._samples


def load_trajectories(
    dataset_path: str,
    success_only: bool = True,
    limit: Optional[int] = None,
) -> PreGeneratedTrajectoryDataset:
    """Load pre-generated trajectory dataset.
    
    Args:
        dataset_path: Path to Arrow/HuggingFace dataset directory
        success_only: Only include successful trajectories
        limit: Maximum number of samples
        
    Returns:
        PreGeneratedTrajectoryDataset instance
    """
    return PreGeneratedTrajectoryDataset(
        dataset_path=dataset_path,
        success_only=success_only,
        limit=limit,
    )
