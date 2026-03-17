"""GeneralThought dataset loader for orchestrator training.

GeneralThought-430K-filtered contains high-quality reasoning examples with:
- Questions and reference answers
- Model reasoning (chain-of-thought traces)
- Verifier scores for quality filtering

Dataset: https://huggingface.co/datasets/natolambert/GeneralThought-430K-filtered
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
class GeneralThoughtSample:
    """Single GeneralThought sample with question, answer, and reasoning."""

    task_id: str
    """Unique task identifier (question_id)"""

    question: str
    """Input question/task"""

    answer: str
    """Ground truth answer (reference_answer or model_answer)"""

    reasoning: Optional[str] = None
    """Model reasoning / chain-of-thought trace"""

    prev_messages: Optional[List[Dict[str, str]]] = None
    """Previous conversation messages for multi-turn context"""

    category: Optional[str] = None
    """Task category (e.g., 'math', 'code', 'reasoning')"""

    verifier_score: Optional[float] = None
    """Quality score from verifier (0-1, higher is better)"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata (community scores, model info, etc.)"""


class GeneralThoughtDataset:
    """GeneralThought dataset loader and iterator.

    Example:
        # Load full training set
        dataset = GeneralThoughtDataset(split="train")

        # Load with quality filtering
        dataset = GeneralThoughtDataset(
            split="train",
            min_verifier_score=0.5,
            limit=1000
        )

        # Iterate samples
        for sample in dataset:
            print(sample.question)
            print(sample.reasoning)  # Chain-of-thought
            print(sample.answer)
    """

    def __init__(
        self,
        split: str = "train",
        min_verifier_score: Optional[float] = None,
        category: Optional[str] = None,
        limit: Optional[int] = None,
        dataset_path: str = "natolambert/GeneralThought-430K-filtered",
        cache_dir: Optional[str] = None,
    ):
        """Initialize GeneralThought dataset.

        Args:
            split: Dataset split ("train")
            min_verifier_score: Minimum verifier score for quality filtering (0-1)
            category: Filter by task category (optional)
            limit: Maximum number of samples to load
            dataset_path: HuggingFace dataset path
            cache_dir: Cache directory for downloaded dataset
        """
        self.split = split
        self.min_verifier_score = min_verifier_score
        self.category = category
        self.limit = limit
        self.dataset_path = dataset_path

        # Check if datasets library is available
        if not HAS_DATASETS:
            raise ImportError(
                "datasets library not installed. Install with: pip install datasets"
            )

        # Load dataset from HuggingFace
        print(f"Loading GeneralThought dataset ({split} split)...")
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
                    f"Failed to load GeneralThought dataset: {e}\n"
                    f"Fallback also failed: {e2}\n"
                    f"Please check dataset path: {dataset_path}"
                ) from e2

        # Apply verifier score filter
        if min_verifier_score is not None:
            print(f"Filtering by verifier_score >= {min_verifier_score}")
            original_len = len(self._dataset)
            self._dataset = self._dataset.filter(
                lambda x: (x.get("verifier_score") or 0) >= min_verifier_score
            )
            print(f"  Kept {len(self._dataset)}/{original_len} samples")

        # Apply category filter
        if category:
            print(f"Filtering by category: {category}")
            self._dataset = self._dataset.filter(
                lambda x: x.get("task") == category
            )

        # Apply limit
        if limit and limit < len(self._dataset):
            print(f"Limiting to {limit} samples")
            self._dataset = self._dataset.select(range(limit))

        print(f"Loaded {len(self._dataset)} samples")

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self._dataset)

    def __iter__(self) -> Iterator[GeneralThoughtSample]:
        """Iterate over samples."""
        for idx in range(len(self._dataset)):
            yield self[idx]

    def __getitem__(self, idx: int) -> GeneralThoughtSample:
        """Get sample by index."""
        raw = self._dataset[idx]

        # Get answer - prefer reference_answer, fall back to model_answer
        answer = raw.get("reference_answer")
        if not answer:
            answer = raw.get("model_answer", "")

        # Parse prev_messages if present (stored as JSON string or list)
        prev_messages = raw.get("prev_messages")
        if isinstance(prev_messages, str):
            try:
                import json
                prev_messages = json.loads(prev_messages)
            except (json.JSONDecodeError, TypeError):
                prev_messages = None

        # Convert to GeneralThoughtSample
        return GeneralThoughtSample(
            task_id=raw.get("question_id") or raw.get("id") or str(idx),
            question=raw.get("question", ""),
            answer=answer,
            reasoning=raw.get("model_reasoning"),
            prev_messages=prev_messages,
            category=raw.get("task"),
            verifier_score=raw.get("verifier_score"),
            metadata={
                k: v
                for k, v in raw.items()
                if k not in [
                    "question_id", "id", "question", "reference_answer",
                    "model_answer", "model_reasoning", "prev_messages",
                    "task", "verifier_score"
                ]
            },
        )

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with counts by category, verifier score distribution, etc.
        """
        stats = {
            "total_samples": len(self._dataset),
            "split": self.split,
        }

        # Count by category/task
        if "task" in self._dataset.column_names:
            categories = {}
            for sample in self._dataset:
                cat = sample.get("task", "unknown")
                categories[cat] = categories.get(cat, 0) + 1
            stats["categories"] = categories

        # Verifier score distribution
        if "verifier_score" in self._dataset.column_names:
            scores = [s.get("verifier_score") for s in self._dataset if s.get("verifier_score") is not None]
            if scores:
                stats["verifier_score"] = {
                    "min": min(scores),
                    "max": max(scores),
                    "mean": sum(scores) / len(scores),
                    "count": len(scores),
                }

        # Count samples with reasoning
        has_reasoning = sum(1 for s in self._dataset if s.get("model_reasoning"))
        stats["samples_with_reasoning"] = has_reasoning

        return stats

    def iter_batches(self, batch_size: int = 32) -> Iterator[List[GeneralThoughtSample]]:
        """Iterate over samples in batches.

        Args:
            batch_size: Number of samples per batch

        Yields:
            Batches of GeneralThoughtSample objects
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


def load_generalthought(
    split: str = "train",
    min_verifier_score: Optional[float] = None,
    limit: Optional[int] = None,
    **kwargs: Any,
) -> GeneralThoughtDataset:
    """Convenience function to load GeneralThought dataset.

    Args:
        split: Dataset split
        min_verifier_score: Minimum quality score
        limit: Maximum samples
        **kwargs: Additional arguments to GeneralThoughtDataset

    Returns:
        GeneralThoughtDataset instance
    """
    return GeneralThoughtDataset(
        split=split,
        min_verifier_score=min_verifier_score,
        limit=limit,
        **kwargs,
    )


# Example usage
if __name__ == "__main__":
    # Load small sample for testing
    dataset = load_generalthought(split="train", limit=10)

    print(f"\nDataset statistics:")
    stats = dataset.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print(f"\nFirst sample:")
    sample = dataset[0]
    print(f"ID: {sample.task_id}")
    print(f"Question: {sample.question[:200]}...")
    print(f"Answer: {sample.answer[:200]}...")
    print(f"Reasoning: {sample.reasoning[:200] if sample.reasoning else 'None'}...")
    print(f"Category: {sample.category}")
    print(f"Verifier Score: {sample.verifier_score}")
