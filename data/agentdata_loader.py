"""Agent Data Collection dataset loader for orchestrator training.

Agent Data Collection aggregates high-quality agent trajectories from 18 domains:
- Web browsing and navigation (mind2web, go-browse-wa)
- Code execution and review (codeact, code_feedback)
- Software engineering (SWE-agent, swe-smith)
- Household tasks (ALFWorld)
- Database/knowledge graph querying

Dataset: https://huggingface.co/datasets/neulab/agent-data-collection
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False


@dataclass
class AgentStep:
    """Single step in an agent trajectory."""

    class_type: str
    """Type of step: 'text_observation', 'api_action', 'message_action'"""

    content: Optional[str] = None
    """Text content for observations or messages"""

    function: Optional[str] = None
    """Function name for api_action steps"""

    kwargs: Dict[str, Any] = field(default_factory=dict)
    """Function arguments for api_action steps"""

    description: Optional[str] = None
    """Reasoning/description for the action (THOUGHT)"""

    source: Optional[str] = None
    """Source of the step: 'user', 'agent', 'environment'"""


@dataclass
class AgentDataSample:
    """Single sample from Agent Data Collection dataset."""

    task_id: str
    """Unique identifier for this trajectory"""

    question: str
    """Initial task/query (from first observation)"""

    answer: str
    """Final outcome or last action taken"""

    trajectory: List[AgentStep]
    """Full sequence of steps in the trajectory"""

    domain: str
    """Source domain (e.g., 'alfworld', 'codeact', 'mind2web')"""

    system_prompt: Optional[str] = None
    """System prompt used for the agent (from SFT format)"""

    num_steps: int = 0
    """Number of steps in the trajectory"""

    has_tool_calls: bool = False
    """Whether trajectory contains api_action steps"""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata"""


class AgentDataCollectionDataset:
    """Load Agent Data Collection from HuggingFace.

    Supports multiple domains and formats:
    - STD format: Standardized ADP schema with structured actions
    - SFT format: Conversational format ready for training

    Example:
        >>> dataset = AgentDataCollectionDataset(
        ...     domains=["agenttuning_alfworld", "codeact"],
        ...     format="sft_openhands",
        ...     limit=1000,
        ... )
        >>> sample = dataset[0]
        >>> print(f"Task: {sample.question}")
        >>> print(f"Steps: {sample.num_steps}")
    """

    # Available domains in the dataset
    DOMAINS = [
        "agenttuning_alfworld",      # Household tasks
        "agenttuning_db",            # Database querying
        "agenttuning_kg",            # Knowledge graphs
        "agenttuning_mind2web",      # Web navigation
        "agenttuning_os",            # OS commands
        "agenttuning_webshop",       # E-commerce
        "code_feedback",             # Code review
        "codeact",                   # Code execution
        "go-browse-wa",              # Web browsing
        "mind2web",                  # Web navigation
        "nebius_SWE-agent-trajectories",  # SWE
        "netnav-live",               # Network navigation
        "netnav-wa",                 # Web navigation
        "openhandsorca_agent",       # General instruction
        "instructswe-gym_openhands_sampled",  # SWE tasks
        "swe-smith",                 # Software engineering
        "synatra",                   # Synthetic
    ]

    # Recommended domains for orchestrator training
    RECOMMENDED_DOMAINS = [
        "codeact",                   # Code execution - most relevant
        "agenttuning_db",            # Database - tool routing
        "agenttuning_webshop",       # E-commerce - multi-step
        "agenttuning_alfworld",      # Household - action planning
    ]

    def __init__(
        self,
        domains: Optional[List[str]] = None,
        format: str = "sft_openhands",
        limit: Optional[int] = None,
        min_steps: int = 2,
        max_steps: Optional[int] = None,
        dataset_path: str = "neulab/agent-data-collection",
    ):
        """Initialize Agent Data Collection dataset.

        Args:
            domains: List of domains to load (default: RECOMMENDED_DOMAINS)
            format: Data format to load:
                - "std": Standardized ADP schema
                - "sft_openhands": OpenHands SFT format (recommended)
                - "sft_sweagent": SWE-Agent format
            limit: Max samples to load per domain
            min_steps: Minimum trajectory steps to include
            max_steps: Maximum trajectory steps to include
            dataset_path: HuggingFace dataset path
        """
        if not HAS_DATASETS:
            raise ImportError("datasets library required: pip install datasets")

        self.domains = domains or self.RECOMMENDED_DOMAINS
        self.format = format
        self.limit = limit
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.dataset_path = dataset_path

        self.samples: List[AgentDataSample] = []
        self._load_data()

    def _load_data(self):
        """Load data from HuggingFace."""
        print(f"Loading Agent Data Collection ({len(self.domains)} domains)...")

        for domain in self.domains:
            try:
                self._load_domain(domain)
            except Exception as e:
                print(f"  Warning: Failed to load {domain}: {e}")
                continue

        print(f"Loaded {len(self.samples)} total samples")

    def _load_domain(self, domain: str):
        """Load a single domain."""
        print(f"  Loading {domain}...")

        # Determine file path based on format
        if self.format == "std":
            data_file = f"{domain}/full_std.jsonl"
        else:
            data_file = f"{domain}/full_sft/full_sft_{self.format.replace('sft_', '')}.jsonl"

        try:
            dataset = load_dataset(
                self.dataset_path,
                data_files=data_file,
                split="train",
            )
        except Exception as e:
            # Try alternate path
            data_file = f"{domain}/full_std.jsonl"
            dataset = load_dataset(
                self.dataset_path,
                data_files=data_file,
                split="train",
            )

        count = 0
        for item in dataset:
            if self.limit and count >= self.limit:
                break

            sample = self._parse_sample(item, domain)
            if sample is None:
                continue

            # Filter by step count
            if sample.num_steps < self.min_steps:
                continue
            if self.max_steps and sample.num_steps > self.max_steps:
                continue

            self.samples.append(sample)
            count += 1

        print(f"    Loaded {count} samples from {domain}")

    def _parse_sample(self, item: Dict, domain: str) -> Optional[AgentDataSample]:
        """Parse a single item into AgentDataSample."""
        try:
            task_id = item.get("id", f"{domain}_{len(self.samples)}")

            # Parse based on format
            if self.format == "std":
                return self._parse_std_format(item, task_id, domain)
            else:
                return self._parse_sft_format(item, task_id, domain)
        except Exception as e:
            return None

    def _parse_std_format(self, item: Dict, task_id: str, domain: str) -> Optional[AgentDataSample]:
        """Parse standardized ADP format."""
        content = item.get("content", [])
        if not content:
            return None

        trajectory = []
        question = ""
        last_action = ""
        has_tool_calls = False

        for step in content:
            class_type = step.get("class_", "unknown")

            agent_step = AgentStep(
                class_type=class_type,
                content=step.get("content"),
                function=step.get("function"),
                kwargs=step.get("kwargs", {}),
                description=step.get("description"),
                source=step.get("source"),
            )
            trajectory.append(agent_step)

            # Extract question from first observation
            if not question and class_type == "text_observation":
                question = step.get("content", "")[:500]

            # Track tool calls
            if class_type == "api_action":
                has_tool_calls = True
                last_action = f"{step.get('function', 'unknown')}({step.get('kwargs', {})})"

        if not question:
            return None

        return AgentDataSample(
            task_id=task_id,
            question=question,
            answer=last_action or "completed",
            trajectory=trajectory,
            domain=domain,
            num_steps=len(trajectory),
            has_tool_calls=has_tool_calls,
            metadata=item.get("details", {}),
        )

    def _parse_sft_format(self, item: Dict, task_id: str, domain: str) -> Optional[AgentDataSample]:
        """Parse SFT conversational format."""
        conversations = item.get("conversations", [])
        if not conversations:
            return None

        trajectory = []
        question = ""
        last_response = ""
        has_tool_calls = False

        for turn in conversations:
            role = turn.get("from", "")
            value = turn.get("value", "")

            if role == "human":
                agent_step = AgentStep(
                    class_type="text_observation",
                    content=value,
                    source="user",
                )
                if not question:
                    question = value[:500]
            else:
                agent_step = AgentStep(
                    class_type="message_action",
                    content=value,
                    source="agent",
                )
                last_response = value[:200]

                # Check for tool calls in response
                if "ACTION:" in value or "```" in value:
                    has_tool_calls = True

            trajectory.append(agent_step)

        if not question:
            return None

        return AgentDataSample(
            task_id=task_id,
            question=question,
            answer=last_response or "completed",
            trajectory=trajectory,
            domain=domain,
            system_prompt=item.get("system"),
            num_steps=len(trajectory),
            has_tool_calls=has_tool_calls,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AgentDataSample:
        return self.samples[idx]

    def __iter__(self) -> Iterator[AgentDataSample]:
        return iter(self.samples)

    def filter_by_domain(self, domain: str) -> List[AgentDataSample]:
        """Get samples from a specific domain."""
        return [s for s in self.samples if s.domain == domain]

    def filter_with_tool_calls(self) -> List[AgentDataSample]:
        """Get only samples that contain tool/API calls."""
        return [s for s in self.samples if s.has_tool_calls]

    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        if not self.samples:
            return {"total": 0}

        domains = {}
        step_counts = []
        tool_call_count = 0

        for s in self.samples:
            domains[s.domain] = domains.get(s.domain, 0) + 1
            step_counts.append(s.num_steps)
            if s.has_tool_calls:
                tool_call_count += 1

        return {
            "total": len(self.samples),
            "domains": domains,
            "avg_steps": sum(step_counts) / len(step_counts),
            "min_steps": min(step_counts),
            "max_steps": max(step_counts),
            "with_tool_calls": tool_call_count,
            "tool_call_pct": tool_call_count / len(self.samples) * 100,
        }


def load_agentdata(
    domains: Optional[List[str]] = None,
    limit: Optional[int] = None,
    **kwargs,
) -> AgentDataCollectionDataset:
    """Convenience function to load Agent Data Collection dataset.

    Args:
        domains: Domains to load (default: recommended set)
        limit: Max samples per domain
        **kwargs: Additional arguments to AgentDataCollectionDataset

    Returns:
        Loaded dataset
    """
    return AgentDataCollectionDataset(
        domains=domains,
        limit=limit,
        **kwargs,
    )


if __name__ == "__main__":
    # Test loading
    print("Testing Agent Data Collection loader...")

    # Load small sample
    dataset = AgentDataCollectionDataset(
        domains=["agenttuning_alfworld"],
        limit=5,
    )

    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\nSample task_id: {sample.task_id}")
        print(f"Domain: {sample.domain}")
        print(f"Question: {sample.question[:100]}...")
        print(f"Steps: {sample.num_steps}")
        print(f"Has tool calls: {sample.has_tool_calls}")

        stats = dataset.get_stats()
        print(f"\nStats: {stats}")
    else:
        print("No samples loaded (dataset may require authentication)")
