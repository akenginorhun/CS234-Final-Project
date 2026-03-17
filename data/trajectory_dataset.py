"""SFT trajectory dataset with HuggingFace integration.

Provides save/load/push capabilities for generated trajectories,
supporting Arrow, Parquet, and JSONL formats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .trajectory_generator import Trajectory, TrajectoryStep
from ..prompt_registry import build_system_prompt


@dataclass
class SFTSample:
    """Single SFT training sample in conversation format."""

    sample_id: str
    """Unique identifier"""

    conversations: List[Dict[str, str]]
    """List of {role, content} conversation turns"""

    tool_calls: List[Dict[str, Any]]
    """Structured tool call records with telemetry"""

    # Ground truth and result
    ground_truth: str
    final_answer: Optional[str]
    success: bool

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
    tools_used: List[str] = field(default_factory=list)
    generation_timestamp: str = ""


def trajectory_to_sft_sample(trajectory: Trajectory) -> SFTSample:
    """Convert a Trajectory to SFT format.

    Args:
        trajectory: Generated trajectory

    Returns:
        SFTSample in conversation format
    """
    # Build conversation format
    conversations = []

    # System message - use the actual system prompt from generation
    # Fall back to generic prompt if not available (for backwards compatibility)
    system_content = trajectory.system_prompt if trajectory.system_prompt else build_system_prompt()
    conversations.append({"role": "system", "content": system_content})

    # User message with the task
    conversations.append({"role": "user", "content": trajectory.task_prompt})

    # Build tool_calls list and assistant responses
    tool_calls = []

    for step in trajectory.steps:
        # Assistant turn with thought + tool selection
        if step.is_final_answer:
            assistant_content = f"THOUGHT: {step.thought}\nFINAL_ANSWER: {step.tool_prompt}"
        else:
            assistant_content = f"THOUGHT: {step.thought}\nTOOL: {step.tool_name}\nINPUT: {step.tool_prompt}"

        conversations.append({"role": "assistant", "content": assistant_content})

        # Tool response (if not final answer)
        if not step.is_final_answer:
            conversations.append({
                "role": "tool",
                "name": step.tool_name,
                "content": step.tool_response,
            })

        # Record tool call with telemetry
        tool_calls.append({
            "turn": step.turn,
            "tool_name": step.tool_name,
            "tool_input": step.tool_prompt,
            "tool_output": step.tool_response,
            "thought": step.thought,
            "is_final_answer": step.is_final_answer,
            "energy_joules": step.energy_joules,
            "latency_seconds": step.latency_seconds,
            "cost_usd": step.cost_usd,
            "tokens": step.tokens,
        })

    return SFTSample(
        sample_id=trajectory.trajectory_id,
        conversations=conversations,
        tool_calls=tool_calls,
        ground_truth=trajectory.ground_truth,
        final_answer=trajectory.final_answer,
        success=trajectory.success,
        total_energy_joules=trajectory.total_energy_joules,
        total_latency_seconds=trajectory.total_latency_seconds,
        total_cost_usd=trajectory.total_cost_usd,
        total_tokens=trajectory.total_tokens,
        num_turns=trajectory.num_turns,
        source_dataset=trajectory.source_dataset,
        source_task_id=trajectory.source_task_id,
        category=trajectory.category,
        teacher_model=trajectory.teacher_model,
        tools_used=trajectory.tools_used,
        generation_timestamp=datetime.now().isoformat(),
    )


class TrajectoryDataset:
    """Dataset for generated trajectories with HuggingFace integration.

    Example:
        # Create from trajectories
        dataset = TrajectoryDataset()
        for traj in trajectories:
            dataset.add_trajectory(traj)

        # Save locally
        dataset.save("data/trajectories/my_dataset")

        # Push to HuggingFace
        dataset.push_to_hub("myorg/my-trajectories", private=True)

        # Load from disk
        dataset = TrajectoryDataset.load("data/trajectories/my_dataset")

        # Convert to HuggingFace Dataset
        hf_dataset = dataset.to_hf_dataset()
    """

    def __init__(self, trajectories: Optional[List[Trajectory]] = None):
        """Initialize dataset.

        Args:
            trajectories: Optional list of trajectories to initialize with
        """
        self._trajectories: List[Trajectory] = []
        self._sft_samples: List[SFTSample] = []

        if trajectories:
            for traj in trajectories:
                self.add_trajectory(traj)

    def add_trajectory(self, trajectory: Trajectory):
        """Add a trajectory and convert to SFT format.

        Args:
            trajectory: Trajectory to add
        """
        self._trajectories.append(trajectory)
        self._sft_samples.append(trajectory_to_sft_sample(trajectory))

    def __len__(self) -> int:
        return len(self._sft_samples)

    def __getitem__(self, idx: int) -> SFTSample:
        return self._sft_samples[idx]

    def __iter__(self) -> Iterator[SFTSample]:
        return iter(self._sft_samples)

    @property
    def trajectories(self) -> List[Trajectory]:
        """Get raw trajectories."""
        return self._trajectories

    @property
    def samples(self) -> List[SFTSample]:
        """Get SFT samples."""
        return self._sft_samples

    def _sample_to_dict(self, sample: SFTSample) -> Dict[str, Any]:
        """Convert SFTSample to dictionary for serialization."""
        return {
            "sample_id": sample.sample_id,
            "conversations": sample.conversations,
            "tool_calls": sample.tool_calls,
            "ground_truth": sample.ground_truth,
            "final_answer": sample.final_answer,
            "success": sample.success,
            "total_energy_joules": sample.total_energy_joules,
            "total_latency_seconds": sample.total_latency_seconds,
            "total_cost_usd": sample.total_cost_usd,
            "total_tokens": sample.total_tokens,
            "num_turns": sample.num_turns,
            "source_dataset": sample.source_dataset,
            "source_task_id": str(sample.source_task_id) if sample.source_task_id else "",
            "category": sample.category,
            "teacher_model": sample.teacher_model,
            "tools_used": sample.tools_used,
            "generation_timestamp": sample.generation_timestamp,
        }

    def to_hf_dataset(self):
        """Convert to HuggingFace Dataset.

        Returns:
            HuggingFace Dataset object
        """
        try:
            from datasets import Dataset
        except ImportError:
            raise ImportError(
                "datasets library required for HuggingFace integration. "
                "Install with: pip install datasets"
            )

        data = [self._sample_to_dict(s) for s in self._sft_samples]
        return Dataset.from_list(data)

    def save(self, path: str, format: str = "arrow"):
        """Save dataset locally.

        Args:
            path: Output directory path
            format: Output format - "arrow", "parquet", or "jsonl"
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if format == "jsonl":
            # Save as JSONL
            output_file = path / "trajectories.jsonl"
            with open(output_file, "w") as f:
                for sample in self._sft_samples:
                    f.write(json.dumps(self._sample_to_dict(sample)) + "\n")

        elif format in ("arrow", "parquet"):
            # Use HuggingFace datasets for arrow/parquet
            hf_dataset = self.to_hf_dataset()
            if format == "arrow":
                hf_dataset.save_to_disk(str(path / "dataset"))
            else:
                hf_dataset.to_parquet(str(path / "trajectories.parquet"))

        else:
            raise ValueError(f"Unknown format: {format}")

        # Save metadata
        metadata = {
            "num_samples": len(self._sft_samples),
            "format": format,
            "created_at": datetime.now().isoformat(),
            "statistics": self.get_statistics(),
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved {len(self._sft_samples)} samples to {path}")

    @classmethod
    def load(cls, path: str) -> "TrajectoryDataset":
        """Load dataset from disk.

        Args:
            path: Directory path containing saved dataset

        Returns:
            Loaded TrajectoryDataset
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Dataset path not found: {path}")

        # Load metadata
        metadata_file = path / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file) as f:
                metadata = json.load(f)
            format = metadata.get("format", "jsonl")
        else:
            # Infer format from files present
            if (path / "trajectories.jsonl").exists():
                format = "jsonl"
            elif (path / "dataset").exists():
                format = "arrow"
            elif (path / "trajectories.parquet").exists():
                format = "parquet"
            else:
                raise FileNotFoundError(f"No recognizable dataset files in {path}")

        dataset = cls()

        if format == "jsonl":
            with open(path / "trajectories.jsonl") as f:
                for line in f:
                    data = json.loads(line)
                    sample = SFTSample(**data)
                    dataset._sft_samples.append(sample)

        elif format == "arrow":
            try:
                from datasets import load_from_disk
            except ImportError:
                raise ImportError("datasets library required: pip install datasets")

            hf_dataset = load_from_disk(str(path / "dataset"))
            for item in hf_dataset:
                sample = SFTSample(**item)
                dataset._sft_samples.append(sample)

        elif format == "parquet":
            try:
                from datasets import Dataset
            except ImportError:
                raise ImportError("datasets library required: pip install datasets")

            hf_dataset = Dataset.from_parquet(str(path / "trajectories.parquet"))
            for item in hf_dataset:
                sample = SFTSample(**item)
                dataset._sft_samples.append(sample)

        print(f"Loaded {len(dataset._sft_samples)} samples from {path}")
        return dataset

    def push_to_hub(
        self,
        repo_id: str,
        private: bool = True,
        token: Optional[str] = None,
        commit_message: str = "Add trajectory dataset",
    ):
        """Push dataset to HuggingFace Hub.

        Args:
            repo_id: HuggingFace repository ID (e.g., "myorg/my-dataset")
            private: Whether to make the dataset private
            token: HuggingFace API token (or use HF_TOKEN env var)
            commit_message: Commit message for the upload
        """
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise ImportError(
                "huggingface_hub library required. "
                "Install with: pip install huggingface_hub"
            )

        # Convert to HF dataset and push
        hf_dataset = self.to_hf_dataset()
        hf_dataset.push_to_hub(
            repo_id,
            private=private,
            token=token,
            commit_message=commit_message,
        )

        # Generate and upload dataset card
        api = HfApi(token=token)
        card_content = self._generate_dataset_card(repo_id)

        api.upload_file(
            path_or_fileobj=card_content.encode(),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Update dataset card",
        )

        print(f"Pushed dataset to: https://huggingface.co/datasets/{repo_id}")

    def _generate_dataset_card(self, repo_id: str) -> str:
        """Generate HuggingFace dataset card (README.md).

        Args:
            repo_id: Repository ID

        Returns:
            Dataset card content as string
        """
        stats = self.get_statistics()

        return f"""---
license: apache-2.0
task_categories:
- text-generation
tags:
- orchestration
- tool-use
- sft
- trajectory
language:
- en
---

# Orchestrator SFT Trajectories

Tool-calling trajectories generated for training orchestrator models.

## Dataset Description

This dataset contains trajectories generated by a teacher model (Gemini 3.0 Flash)
solving tasks using various tools. Each trajectory includes:
- Full conversation history in SFT format
- Per-step telemetry (energy, latency, cost)
- Ground truth answers and success labels

## Statistics

| Metric | Value |
|--------|-------|
| Total samples | {stats['total_samples']} |
| Success rate | {stats['success_rate']:.1%} |
| Avg turns per trajectory | {stats['avg_turns']:.1f} |
| Avg energy per trajectory | {stats['avg_energy_joules']:.4f} J |
| Avg latency per trajectory | {stats['avg_latency_seconds']:.2f} s |
| Avg cost per trajectory | ${stats['avg_cost_usd']:.6f} |

## Source Datasets

{self._format_source_breakdown(stats)}

## Tools Used

{self._format_tools_breakdown(stats)}

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("{repo_id}")

# Access a sample
sample = dataset['train'][0]
print(sample['conversations'])
print(f"Success: {{sample['success']}}")
print(f"Energy: {{sample['total_energy_joules']}} J")
```

## Schema

Each sample contains:
- `sample_id`: Unique identifier
- `conversations`: List of {{role, content}} turns (system, user, assistant, tool)
- `tool_calls`: Detailed tool call records with telemetry
- `ground_truth`: Expected answer
- `final_answer`: Model's answer
- `success`: Whether answer was correct
- `total_energy_joules`: Total energy consumed
- `total_latency_seconds`: Total execution time
- `total_cost_usd`: Total API costs
- `num_turns`: Number of steps
- `source_dataset`: Origin dataset
- `teacher_model`: Model used for generation

---

Generated with [Intelligence Per Watt](https://github.com/anthropics/intelligence-per-watt) orchestrator
"""

    def _format_source_breakdown(self, stats: Dict) -> str:
        """Format source dataset breakdown for dataset card."""
        sources = stats.get('sources', {})
        if not sources:
            return "- Mixed sources"

        lines = []
        for source, count in sources.items():
            pct = count / stats['total_samples'] * 100
            lines.append(f"- {source}: {count} ({pct:.1f}%)")
        return "\n".join(lines)

    def _format_tools_breakdown(self, stats: Dict) -> str:
        """Format tools breakdown for dataset card."""
        tools = stats.get('tools', {})
        if not tools:
            return "- Various tools"

        lines = []
        for tool, count in sorted(tools.items(), key=lambda x: -x[1]):
            lines.append(f"- {tool}: {count} uses")
        return "\n".join(lines)

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with statistics
        """
        if not self._sft_samples:
            return {
                "total_samples": 0,
                "success_count": 0,
                "failure_count": 0,
                "success_rate": 0,
                "avg_turns": 0,
                "avg_energy_joules": 0,
                "avg_latency_seconds": 0,
                "avg_cost_usd": 0,
                "total_energy_joules": 0,
                "total_latency_seconds": 0,
                "total_cost_usd": 0,
                "sources": {},
                "tools": {},
            }

        successes = sum(1 for s in self._sft_samples if s.success)
        total_energy = sum(s.total_energy_joules for s in self._sft_samples)
        total_latency = sum(s.total_latency_seconds for s in self._sft_samples)
        total_cost = sum(s.total_cost_usd for s in self._sft_samples)
        total_turns = sum(s.num_turns for s in self._sft_samples)

        # Count by source
        sources = {}
        for s in self._sft_samples:
            src = s.source_dataset or "unknown"
            sources[src] = sources.get(src, 0) + 1

        # Count tool usage
        tools = {}
        for s in self._sft_samples:
            for tool in s.tools_used:
                tools[tool] = tools.get(tool, 0) + 1

        n = len(self._sft_samples)
        return {
            "total_samples": n,
            "success_count": successes,
            "failure_count": n - successes,
            "success_rate": successes / n if n > 0 else 0,
            "avg_turns": total_turns / n if n > 0 else 0,
            "avg_energy_joules": total_energy / n if n > 0 else 0,
            "avg_latency_seconds": total_latency / n if n > 0 else 0,
            "avg_cost_usd": total_cost / n if n > 0 else 0,
            "total_energy_joules": total_energy,
            "total_latency_seconds": total_latency,
            "total_cost_usd": total_cost,
            "sources": sources,
            "tools": tools,
        }

    def filter(
        self,
        success_only: bool = False,
        failure_only: bool = False,
        max_energy: Optional[float] = None,
        max_cost: Optional[float] = None,
        max_turns: Optional[int] = None,
        source_dataset: Optional[str] = None,
    ) -> "TrajectoryDataset":
        """Filter trajectories by criteria.

        Args:
            success_only: Only include successful trajectories
            failure_only: Only include failed trajectories
            max_energy: Maximum energy in Joules
            max_cost: Maximum cost in USD
            max_turns: Maximum number of turns
            source_dataset: Filter by source dataset name

        Returns:
            New TrajectoryDataset with filtered samples
        """
        filtered = TrajectoryDataset()

        for i, sample in enumerate(self._sft_samples):
            # Apply filters
            if success_only and not sample.success:
                continue
            if failure_only and sample.success:
                continue
            if max_energy is not None and sample.total_energy_joules > max_energy:
                continue
            if max_cost is not None and sample.total_cost_usd > max_cost:
                continue
            if max_turns is not None and sample.num_turns > max_turns:
                continue
            if source_dataset is not None and sample.source_dataset != source_dataset:
                continue

            # Add to filtered dataset
            filtered._sft_samples.append(sample)
            if i < len(self._trajectories):
                filtered._trajectories.append(self._trajectories[i])

        return filtered
