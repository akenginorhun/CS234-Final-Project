"""Mixed dataset for combining multiple data sources with configurable weighting.

Supports combining ToolScale and GeneralThought datasets for training
an orchestrator that can both use tools and reason effectively.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .toolscale_loader import ToolScaleSample
from .generalthought_loader import GeneralThoughtSample
from .agentdata_loader import AgentDataSample


@dataclass
class UnifiedSample:
    """Unified sample format for mixed dataset training.

    This provides a common interface for both ToolScale and GeneralThought
    samples, with all fields needed for GRPO training.
    """

    task_id: str
    """Unique identifier for the sample"""

    question: str
    """Input question/task"""

    answer: str
    """Ground truth answer"""

    reasoning: Optional[str] = None
    """Chain-of-thought reasoning (from GeneralThought)"""

    trajectory: Optional[List[Dict[str, Any]]] = None
    """Reference tool-calling trajectory (from ToolScale)"""

    prev_messages: Optional[List[Dict[str, str]]] = None
    """Previous conversation context"""

    category: Optional[str] = None
    """Task category"""

    source: str = ""
    """Source dataset name ('toolscale' or 'generalthought')"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata from source dataset"""

    @classmethod
    def from_toolscale(cls, sample: ToolScaleSample) -> "UnifiedSample":
        """Convert ToolScale sample to unified format."""
        return cls(
            task_id=sample.task_id,
            question=sample.question,
            answer=sample.answer,
            reasoning=None,  # ToolScale doesn't have explicit reasoning
            trajectory=sample.trajectory,
            prev_messages=None,
            category=sample.category,
            source="toolscale",
            metadata=sample.metadata or {},
        )

    @classmethod
    def from_generalthought(cls, sample: GeneralThoughtSample) -> "UnifiedSample":
        """Convert GeneralThought sample to unified format."""
        return cls(
            task_id=sample.task_id,
            question=sample.question,
            answer=sample.answer,
            reasoning=sample.reasoning,
            trajectory=None,  # GeneralThought doesn't have tool trajectories
            prev_messages=sample.prev_messages,
            category=sample.category,
            source="generalthought",
            metadata=sample.metadata or {},
        )

    @classmethod
    def from_agentdata(cls, sample: AgentDataSample) -> "UnifiedSample":
        """Convert Agent Data Collection sample to unified format."""
        # Convert trajectory steps to list of dicts
        trajectory = None
        if sample.trajectory:
            trajectory = [
                {
                    "class": step.class_type,
                    "content": step.content,
                    "function": step.function,
                    "kwargs": step.kwargs,
                    "description": step.description,
                }
                for step in sample.trajectory
            ]

        return cls(
            task_id=sample.task_id,
            question=sample.question,
            answer=sample.answer,
            reasoning=None,  # Agent trajectories are action-based, not reasoning
            trajectory=trajectory,
            prev_messages=None,
            category=sample.domain,  # Use domain as category
            source="agentdata",
            metadata=sample.metadata or {},
        )


class MixedDataset:
    """Combined dataset with configurable weighting between data sources.

    Supports mixing multiple datasets (e.g., ToolScale + GeneralThought)
    with configurable sampling weights.

    Example:
        from orchestrator.data import ToolScaleDataset, GeneralThoughtDataset

        toolscale = ToolScaleDataset(limit=1000)
        generalthought = GeneralThoughtDataset(limit=1000)

        mixed = MixedDataset([
            ("toolscale", toolscale, 0.5),
            ("generalthought", generalthought, 0.5),
        ])

        for batch in mixed.iter_batches(batch_size=16):
            for sample in batch:
                print(f"[{sample.source}] {sample.question[:50]}...")
    """

    def __init__(
        self,
        datasets: List[Tuple[str, Any, float]],
        seed: int = 42,
        shuffle: bool = True,
    ):
        """Initialize mixed dataset.

        Args:
            datasets: List of (name, dataset, weight) tuples
                      e.g., [("toolscale", ts_dataset, 0.5), ("gt", gt_dataset, 0.5)]
            seed: Random seed for reproducibility
            shuffle: Whether to shuffle samples
        """
        if not datasets:
            raise ValueError("At least one dataset must be provided")

        self.datasets = datasets
        self.seed = seed
        self.shuffle = shuffle
        self.rng = random.Random(seed)

        # Normalize weights to sum to 1.0
        total_weight = sum(weight for _, _, weight in datasets)
        self.normalized_weights = [weight / total_weight for _, _, weight in datasets]

        # Build unified sample list
        self._samples: List[UnifiedSample] = []
        self._build_samples()

        print(f"MixedDataset: {len(self._samples)} total samples")
        for name, ds, weight in datasets:
            norm_weight = weight / total_weight
            print(f"  {name}: {len(ds)} samples, weight={norm_weight:.2%}")

    def _build_samples(self):
        """Build unified sample list from all datasets."""
        for name, dataset, _ in self.datasets:
            for sample in dataset:
                if isinstance(sample, ToolScaleSample):
                    unified = UnifiedSample.from_toolscale(sample)
                elif isinstance(sample, GeneralThoughtSample):
                    unified = UnifiedSample.from_generalthought(sample)
                elif isinstance(sample, AgentDataSample):
                    unified = UnifiedSample.from_agentdata(sample)
                else:
                    # Generic conversion for unknown sample types
                    unified = UnifiedSample(
                        task_id=getattr(sample, "task_id", str(len(self._samples))),
                        question=getattr(sample, "question", ""),
                        answer=getattr(sample, "answer", ""),
                        reasoning=getattr(sample, "reasoning", None),
                        trajectory=getattr(sample, "trajectory", None),
                        source=name,
                    )
                self._samples.append(unified)

        if self.shuffle:
            self.rng.shuffle(self._samples)

    def __len__(self) -> int:
        """Return total number of samples."""
        return len(self._samples)

    def __iter__(self) -> Iterator[UnifiedSample]:
        """Iterate over all samples."""
        for sample in self._samples:
            yield sample

    def __getitem__(self, idx: int) -> UnifiedSample:
        """Get sample by index."""
        return self._samples[idx]

    def iter_batches(
        self,
        batch_size: int = 32,
        respect_weights: bool = False,
    ) -> Iterator[List[UnifiedSample]]:
        """Iterate over samples in batches.

        Args:
            batch_size: Number of samples per batch
            respect_weights: If True, sample according to dataset weights.
                           If False, iterate sequentially through shuffled samples.

        Yields:
            Batches of UnifiedSample objects
        """
        if respect_weights:
            # Sample according to weights
            yield from self._weighted_batch_iterator(batch_size)
        else:
            # Sequential iteration through shuffled samples
            batch = []
            for sample in self._samples:
                batch.append(sample)
                if len(batch) == batch_size:
                    yield batch
                    batch = []

            # Yield remaining samples
            if batch:
                yield batch

    def _weighted_batch_iterator(self, batch_size: int) -> Iterator[List[UnifiedSample]]:
        """Sample batches according to dataset weights."""
        # Build index lists for each dataset
        indices_by_source = {}
        for i, sample in enumerate(self._samples):
            source = sample.source
            if source not in indices_by_source:
                indices_by_source[source] = []
            indices_by_source[source].append(i)

        # Calculate samples per source per batch
        samples_per_source = []
        for (name, _, _), weight in zip(self.datasets, self.normalized_weights):
            count = max(1, int(batch_size * weight))
            samples_per_source.append((name, count))

        # Adjust to ensure batch_size is met
        total = sum(count for _, count in samples_per_source)
        if total != batch_size:
            # Adjust largest source
            name, count = max(samples_per_source, key=lambda x: x[1])
            idx = next(i for i, (n, _) in enumerate(samples_per_source) if n == name)
            samples_per_source[idx] = (name, count + (batch_size - total))

        # Keep track of position in each source
        positions = {name: 0 for name, _, _ in self.datasets}

        # Estimate number of batches
        min_batches = min(
            len(indices_by_source.get(name, [])) // count
            for (name, count) in samples_per_source
            if count > 0 and name in indices_by_source
        )

        for _ in range(min_batches):
            batch = []
            for name, count in samples_per_source:
                if name not in indices_by_source:
                    continue
                indices = indices_by_source[name]
                pos = positions[name]
                for i in range(count):
                    if pos + i < len(indices):
                        batch.append(self._samples[indices[pos + i]])
                positions[name] = pos + count

            if len(batch) >= batch_size:
                self.rng.shuffle(batch)
                yield batch[:batch_size]

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with counts by source, category, etc.
        """
        stats = {
            "total_samples": len(self._samples),
            "sources": {},
            "categories": {},
        }

        for sample in self._samples:
            # Count by source
            source = sample.source
            if source not in stats["sources"]:
                stats["sources"][source] = 0
            stats["sources"][source] += 1

            # Count by category
            cat = sample.category or "unknown"
            if cat not in stats["categories"]:
                stats["categories"][cat] = 0
            stats["categories"][cat] += 1

        # Percentage with reasoning
        with_reasoning = sum(1 for s in self._samples if s.reasoning)
        stats["samples_with_reasoning"] = with_reasoning
        stats["reasoning_percentage"] = with_reasoning / len(self._samples) * 100 if self._samples else 0

        # Percentage with trajectory
        with_trajectory = sum(1 for s in self._samples if s.trajectory)
        stats["samples_with_trajectory"] = with_trajectory
        stats["trajectory_percentage"] = with_trajectory / len(self._samples) * 100 if self._samples else 0

        return stats

    def reshuffle(self, seed: Optional[int] = None):
        """Reshuffle the samples.

        Args:
            seed: New random seed (optional)
        """
        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)
        self.rng.shuffle(self._samples)


# Convenience function
def create_mixed_dataset(
    toolscale_dataset: Optional[Any] = None,
    generalthought_dataset: Optional[Any] = None,
    agentdata_dataset: Optional[Any] = None,
    toolscale_weight: float = 0.5,
    generalthought_weight: float = 0.5,
    agentdata_weight: float = 0.0,
    seed: int = 42,
) -> MixedDataset:
    """Create a mixed dataset from ToolScale, GeneralThought, and Agent Data Collection.

    Args:
        toolscale_dataset: ToolScaleDataset instance (optional)
        generalthought_dataset: GeneralThoughtDataset instance (optional)
        agentdata_dataset: AgentDataCollectionDataset instance (optional)
        toolscale_weight: Weight for ToolScale samples
        generalthought_weight: Weight for GeneralThought samples
        agentdata_weight: Weight for Agent Data Collection samples
        seed: Random seed

    Returns:
        MixedDataset instance
    """
    datasets = []

    if toolscale_dataset is not None:
        datasets.append(("toolscale", toolscale_dataset, toolscale_weight))

    if generalthought_dataset is not None:
        datasets.append(("generalthought", generalthought_dataset, generalthought_weight))

    if agentdata_dataset is not None:
        datasets.append(("agentdata", agentdata_dataset, agentdata_weight))

    if not datasets:
        raise ValueError("At least one dataset must be provided")

    return MixedDataset(datasets, seed=seed)


# Example usage
if __name__ == "__main__":
    from .toolscale_loader import ToolScaleDataset
    from .generalthought_loader import GeneralThoughtDataset

    print("Loading datasets...")
    ts = ToolScaleDataset(limit=50)
    gt = GeneralThoughtDataset(limit=50)

    print("\nCreating mixed dataset...")
    mixed = create_mixed_dataset(
        toolscale_dataset=ts,
        generalthought_dataset=gt,
        toolscale_weight=0.5,
        generalthought_weight=0.5,
    )

    print(f"\nStatistics:")
    stats = mixed.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print(f"\nFirst 5 samples:")
    for i, sample in enumerate(mixed):
        if i >= 5:
            break
        print(f"  [{sample.source}] {sample.question[:60]}...")

    print(f"\nBatch iteration (batch_size=8):")
    for i, batch in enumerate(mixed.iter_batches(batch_size=8)):
        sources = [s.source for s in batch]
        print(f"  Batch {i}: {len(batch)} samples, sources={dict((s, sources.count(s)) for s in set(sources))}")
        if i >= 2:
            break
