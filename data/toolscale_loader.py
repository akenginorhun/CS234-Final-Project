"""ToolScale dataset loader for orchestrator training.

ToolScale is NVIDIA's dataset for tool-calling orchestration with 1M+ examples.
Dataset: https://huggingface.co/datasets/nvidia/ToolScale
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

# Optional import - only needed for actual dataset loading
try:
    from datasets import load_dataset, Dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    Dataset = None  # type: ignore
    load_dataset = None  # type: ignore


@dataclass
class ToolScaleSample:
    """Single ToolScale sample with question, answer, and trajectory."""

    task_id: str
    """Unique task identifier"""

    question: str
    """Input question/task"""

    answer: str
    """Ground truth answer"""

    category: Optional[str] = None
    """Task category (e.g., 'math', 'code', 'search')"""

    difficulty: Optional[str] = None
    """Difficulty level (e.g., 'easy', 'medium', 'hard')"""

    trajectory: Optional[List[Dict[str, Any]]] = None
    """Reference tool-calling trajectory (for supervised learning)"""

    metadata: Dict[str, Any] = None
    """Additional metadata"""

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ToolScaleDataset:
    """ToolScale dataset loader and iterator.

    Example:
        # Load full training set
        dataset = ToolScaleDataset(split="train")

        # Load with filtering
        dataset = ToolScaleDataset(
            split="train",
            category="math",
            limit=1000
        )

        # Iterate samples
        for sample in dataset:
            print(sample.question)
            print(sample.answer)
    """

    def __init__(
        self,
        split: str = "train",
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
        limit: Optional[int] = None,
        dataset_path: str = "nvidia/ToolScale",
        cache_dir: Optional[str] = None,
    ):
        """Initialize ToolScale dataset.

        Args:
            split: Dataset split ("train", "validation", "test")
            category: Filter by category (optional)
            difficulty: Filter by difficulty (optional)
            limit: Maximum number of samples to load
            dataset_path: HuggingFace dataset path
            cache_dir: Cache directory for downloaded dataset
        """
        self.split = split
        self.category = category
        self.difficulty = difficulty
        self.limit = limit
        self.dataset_path = dataset_path

        # Check if datasets library is available
        if not HAS_DATASETS:
            raise ImportError(
                "datasets library not installed. Install with: pip install datasets"
            )

        # Load dataset from HuggingFace
        print(f"Loading ToolScale dataset ({split} split)...")
        try:
            self._dataset = load_dataset(
                dataset_path,
                split=split,
                cache_dir=cache_dir,
            )
        except Exception as e:
            # Fallback: try loading without split specification
            print(f"Failed to load with split={split}, trying default loading...")
            try:
                full_dataset = load_dataset(dataset_path, cache_dir=cache_dir)
                if split in full_dataset:
                    self._dataset = full_dataset[split]
                else:
                    # Use train split as fallback
                    print(f"Split '{split}' not found, using 'train' split")
                    self._dataset = full_dataset["train"]
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to load ToolScale dataset: {e}\n"
                    f"Fallback also failed: {e2}\n"
                    f"Please check dataset path: {dataset_path}"
                ) from e2

        # Apply filters
        if category:
            print(f"Filtering by category: {category}")
            self._dataset = self._dataset.filter(
                lambda x: x.get("category") == category
            )

        if difficulty:
            print(f"Filtering by difficulty: {difficulty}")
            self._dataset = self._dataset.filter(
                lambda x: x.get("difficulty") == difficulty
            )

        # Apply limit
        if limit and limit < len(self._dataset):
            print(f"Limiting to {limit} samples")
            self._dataset = self._dataset.select(range(limit))

        print(f"Loaded {len(self._dataset)} samples")

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self._dataset)

    def __iter__(self) -> Iterator[ToolScaleSample]:
        """Iterate over samples."""
        for idx in range(len(self._dataset)):
            yield self[idx]

    def __getitem__(self, idx: int) -> ToolScaleSample:
        """Get sample by index."""
        raw = self._dataset[idx]

        # Convert to ToolScaleSample
        # Note: Actual field names depend on ToolScale dataset schema
        # This is a generic implementation that should be adapted
        return ToolScaleSample(
            task_id=raw.get("id") or raw.get("task_id") or str(idx),
            question=raw.get("question") or raw.get("query") or raw.get("input", ""),
            answer=raw.get("answer") or raw.get("output") or raw.get("target", ""),
            category=raw.get("category"),
            difficulty=raw.get("difficulty") or raw.get("level"),
            trajectory=raw.get("trajectory") or raw.get("tool_calls"),
            metadata={
                k: v
                for k, v in raw.items()
                if k not in ["id", "task_id", "question", "answer", "category", "difficulty", "trajectory"]
            },
        )

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with counts by category, difficulty, etc.
        """
        stats = {
            "total_samples": len(self._dataset),
            "split": self.split,
        }

        # Count by category
        if "category" in self._dataset.column_names:
            categories = {}
            for sample in self._dataset:
                cat = sample.get("category", "unknown")
                categories[cat] = categories.get(cat, 0) + 1
            stats["categories"] = categories

        # Count by difficulty
        if "difficulty" in self._dataset.column_names:
            difficulties = {}
            for sample in self._dataset:
                diff = sample.get("difficulty") or sample.get("level", "unknown")
                difficulties[diff] = difficulties.get(diff, 0) + 1
            stats["difficulties"] = difficulties

        return stats

    def iter_batches(self, batch_size: int = 32) -> Iterator[List[ToolScaleSample]]:
        """Iterate over samples in batches.

        Args:
            batch_size: Number of samples per batch

        Yields:
            Batches of ToolScaleSample objects
        """
        batch = []
        for sample in self:
            batch.append(sample)
            if len(batch) == batch_size:
                yield batch
                batch = []

        # Yield remaining samples
        if batch:
            yield batch

    def to_hf_dataset(self) -> Dataset:
        """Return underlying HuggingFace dataset."""
        return self._dataset


def load_toolscale(
    split: str = "train",
    limit: Optional[int] = None,
    **kwargs: Any,
) -> ToolScaleDataset:
    """Convenience function to load ToolScale dataset.

    Args:
        split: Dataset split
        limit: Maximum samples
        **kwargs: Additional arguments to ToolScaleDataset

    Returns:
        ToolScaleDataset instance
    """
    return ToolScaleDataset(split=split, limit=limit, **kwargs)


# Example usage
if __name__ == "__main__":
    # Load small sample for testing
    dataset = load_toolscale(split="train", limit=10)

    print(f"\nDataset statistics:")
    print(dataset.get_statistics())

    print(f"\nFirst sample:")
    sample = dataset[0]
    print(f"ID: {sample.task_id}")
    print(f"Question: {sample.question[:100]}...")
    print(f"Answer: {sample.answer[:100]}...")
    print(f"Category: {sample.category}")
    print(f"Difficulty: {sample.difficulty}")
