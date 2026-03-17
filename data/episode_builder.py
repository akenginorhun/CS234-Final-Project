"""Build RL episodes from ToolScale samples with cached telemetry.

An episode consists of:
- Initial state (task/question)
- Sequence of (action, observation, reward) tuples
- Final answer and correctness judgment
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .toolscale_loader import ToolScaleSample
from .telemetry_cache import TelemetryCache, TelemetryProfile, hash_task


# Cache API key at module load time (before worker threads spawn)
_OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
_GRADER_CLIENT = None


def _get_grader_client():
    """Get or create the grader OpenAI client with cached API key."""
    global _GRADER_CLIENT
    if _GRADER_CLIENT is None and _OPENAI_API_KEY:
        from openai import OpenAI
        _GRADER_CLIENT = OpenAI(api_key=_OPENAI_API_KEY)
    return _GRADER_CLIENT


# LLM-based grading prompt - robust and fair to prevent reward hacking
LLM_GRADER_PROMPT = """You are evaluating whether a predicted answer matches the expected answer.

EXPECTED ANSWER: {expected}
PREDICTED ANSWER: {predicted}

EVALUATION CRITERIA:
1. SEMANTIC EQUIVALENCE: The predicted answer must convey the same meaning/value as expected
2. FORMATTING: Different formats are acceptable (e.g., "10", "10.0", "ten", "10 dollars" all match "10")
3. PHRASING: The answer may be embedded in a sentence (e.g., "The answer is 42" matches "42")
4. PRECISION: For numbers, reasonable rounding is acceptable (e.g., 3.14159 matches 3.14)
5. CASE: Case differences are ignored for text answers

IMPORTANT:
- Focus ONLY on whether the final answer value matches
- Ignore any reasoning or intermediate steps
- Be strict: partial matches or approximations outside normal tolerance are INCORRECT

Reply with EXACTLY one word: CORRECT or INCORRECT"""


def grade_answer_llm(predicted: str, expected: str, client=None) -> bool:
    """Grade an answer using GPT-4o-mini as judge.

    Uses the OpenAI Chat Completions API for robust grading.

    Args:
        predicted: The model's answer
        expected: Ground truth answer
        client: Optional OpenAI client (creates one if not provided)

    Returns:
        True if answer is correct according to LLM judge
    """
    if not predicted or not expected:
        return False

    # First try fast heuristic matching
    if grade_answer(predicted, expected):
        return True

    # Fall back to LLM grading with GPT-5-mini (fast and cheap)
    try:
        if client is None:
            client = _get_grader_client()
            if client is None:
                # No API key available, fall back to heuristic (already tried above)
                return False

        prompt = LLM_GRADER_PROMPT.format(
            expected=expected[:500],
            predicted=predicted[:500],
        )

        # Use chat completions API with GPT-5-mini
        response = client.chat.completions.create(
            model="gpt-5-mini-2025-08-07",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=1024,
        )

        result = response.choices[0].message.content.strip().upper()
        return result == "CORRECT" or result.startswith("CORRECT")

    except Exception as e:
        print(f"LLM grading error: {e}")
        return False


def extract_answer(text: str) -> str:
    """Extract the core answer from a potentially verbose response.

    Handles patterns like:
    - "The answer is 4"
    - "Result: 4.0"
    - "4" (unchanged)
    - "Therefore, the answer is approximately 4"
    """
    text = text.strip()

    # Common answer patterns
    patterns = [
        r"(?:the\s+)?answer\s+is[:\s]+(.+?)(?:\.|$)",
        r"result[:\s]+(.+?)(?:\.|$)",
        r"=\s*(.+?)(?:\.|$)",
        r"therefore[,\s]+(?:the\s+)?(?:answer\s+is\s+)?(.+?)(?:\.|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return text


def normalize_number(s: str) -> Optional[float]:
    """Try to parse a string as a number.

    Returns None if not a valid number.
    """
    s = s.strip().lower()
    # Remove common suffixes
    s = re.sub(r'[,\s]', '', s)  # Remove commas and spaces
    s = re.sub(r'\.0+$', '', s)  # Remove trailing .0

    try:
        return float(s)
    except ValueError:
        return None


def grade_answer(predicted: str, expected: str, tolerance: float = 1e-6) -> bool:
    """Grade an answer against expected, with smart matching.

    Handles:
    - Exact string match (case-insensitive)
    - Numeric comparison with tolerance
    - Answer extraction from verbose responses

    Args:
        predicted: The model's answer
        expected: Ground truth answer
        tolerance: Tolerance for numeric comparisons

    Returns:
        True if answer is correct
    """
    # Clean up inputs
    predicted = predicted.strip()
    expected = expected.strip()

    # Exact match (case-insensitive)
    if predicted.lower() == expected.lower():
        return True

    # Try extracting core answer
    pred_extracted = extract_answer(predicted)
    exp_extracted = extract_answer(expected)

    if pred_extracted.lower() == exp_extracted.lower():
        return True

    # Try numeric comparison
    pred_num = normalize_number(pred_extracted)
    exp_num = normalize_number(exp_extracted)

    if pred_num is not None and exp_num is not None:
        if exp_num == 0:
            return abs(pred_num) < tolerance
        else:
            return abs(pred_num - exp_num) / abs(exp_num) < tolerance

    # No match
    return False


@dataclass
class Action:
    """Orchestrator action: thought + tool selection + tool prompt."""

    thought: str
    """Reasoning about what to do next"""

    tool_name: str
    """Selected tool (e.g., 'calculator', 'ollama:llama3.2:1b', 'openai:gpt-4o')"""

    tool_prompt: str
    """Prompt/query to send to the tool"""

    is_final_answer: bool = False
    """Whether this action provides the final answer"""


@dataclass
class Observation:
    """Result from executing an action."""

    content: str
    """Tool response content"""

    telemetry: TelemetryProfile
    """Cached telemetry profile for this tool-task pair"""


@dataclass
class EpisodeStep:
    """Single step in an episode."""

    turn: int
    """Step number (0-indexed)"""

    action: Action
    """Action taken"""

    observation: Observation
    """Result of action"""


@dataclass
class Episode:
    """Complete RL episode with rewards."""

    task_id: str
    """Unique task identifier"""

    initial_prompt: str
    """Initial question/task"""

    steps: List[EpisodeStep] = field(default_factory=list)
    """Sequence of (action, observation) pairs"""

    final_answer: str = ""
    """Final answer produced by orchestrator"""

    ground_truth: str = ""
    """Ground truth answer"""

    correct: bool = False
    """Whether final answer matches ground truth"""

    # Aggregate metrics
    total_energy_joules: float = 0.0
    total_power_watts: float = 0.0
    total_latency_seconds: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    max_power_watts: float = 0.0
    total_forward_passes: int = 0
    """Total number of LLM forward passes (inference calls)"""

    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_step(self, action: Action, observation: Observation):
        """Add a step to the episode and update metrics.

        Args:
            action: Action taken
            observation: Observation received
        """
        step = EpisodeStep(
            turn=len(self.steps),
            action=action,
            observation=observation,
        )
        self.steps.append(step)

        # Update aggregate metrics
        self.total_energy_joules += observation.telemetry.avg_energy_joules
        self.total_power_watts += observation.telemetry.avg_power_watts
        self.total_latency_seconds += observation.telemetry.avg_latency_seconds
        self.total_cost_usd += observation.telemetry.avg_cost_usd
        self.total_tokens += observation.telemetry.avg_tokens
        self.total_forward_passes += observation.telemetry.num_forward_passes
        self.max_power_watts = max(
            self.max_power_watts, observation.telemetry.avg_power_watts
        )

        # Update final answer if this is a final action
        if action.is_final_answer:
            self.final_answer = observation.content

    def num_turns(self) -> int:
        """Return number of turns in episode."""
        return len(self.steps)

    def compute_ipj(self) -> float:
        """Compute Intelligence Per Joule (IPJ).

        IPJ = accuracy / energy_joules

        Returns:
            Intelligence Per Joule score (higher is better).
            Returns 0.0 if energy is zero or answer is incorrect.
        """
        if self.total_energy_joules <= 0:
            return 0.0
        accuracy_score = 1.0 if self.correct else 0.0
        return accuracy_score / self.total_energy_joules

    def compute_intelligence_per_dollar(self) -> float:
        """Compute Intelligence Per Dollar.

        Returns:
            Intelligence per dollar (higher is better).
            Returns infinity if cost is zero.
        """
        if self.total_cost_usd <= 0:
            return float('inf') if self.correct else 0.0
        accuracy_score = 1.0 if self.correct else 0.0
        return accuracy_score / self.total_cost_usd

    def compute_intelligence_per_second(self) -> float:
        """Compute Intelligence Per Second (throughput).

        Returns:
            Intelligence per second (higher is better).
        """
        if self.total_latency_seconds <= 0:
            return float('inf') if self.correct else 0.0
        accuracy_score = 1.0 if self.correct else 0.0
        return accuracy_score / self.total_latency_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Convert episode to dictionary for serialization."""
        return {
            "task_id": self.task_id,
            "initial_prompt": self.initial_prompt,
            "steps": [
                {
                    "turn": step.turn,
                    "thought": step.action.thought,
                    "tool": step.action.tool_name,
                    "tool_prompt": step.action.tool_prompt,
                    "observation": step.observation.content[:200],  # truncate
                    "energy_joules": step.observation.telemetry.avg_energy_joules,
                    "latency_seconds": step.observation.telemetry.avg_latency_seconds,
                    "cost_usd": step.observation.telemetry.avg_cost_usd,
                }
                for step in self.steps
            ],
            "final_answer": self.final_answer,
            "ground_truth": self.ground_truth,
            "correct": self.correct,
            "total_energy_joules": self.total_energy_joules,
            "total_latency_seconds": self.total_latency_seconds,
            "total_cost_usd": self.total_cost_usd,
            "total_tokens": self.total_tokens,
            "total_forward_passes": self.total_forward_passes,
            "num_turns": self.num_turns(),
            # Efficiency metrics
            "ipj": self.compute_ipj(),
            "intelligence_per_dollar": self.compute_intelligence_per_dollar(),
            "intelligence_per_second": self.compute_intelligence_per_second(),
        }


class EpisodeBuilder:
    """Build RL episodes from ToolScale samples using cached telemetry.

    Example:
        cache = TelemetryCache("data/telemetry_cache.db")
        builder = EpisodeBuilder(cache)

        # Build episode from sample
        sample = ToolScaleSample(...)
        episode = builder.build_from_sample(sample, tool_name="calculator")

        # Check episode metrics
        print(f"Energy: {episode.total_energy_joules}J")
        print(f"Cost: ${episode.total_cost_usd}")
        print(f"Correct: {episode.correct}")
    """

    def __init__(self, telemetry_cache: TelemetryCache):
        """Initialize episode builder.

        Args:
            telemetry_cache: Cache for retrieving telemetry profiles
        """
        self.cache = telemetry_cache

    def build_from_sample(
        self,
        sample: ToolScaleSample,
        tool_name: str,
        grader_fn: Optional[callable] = None,
    ) -> Episode:
        """Build single-turn episode from sample using specified tool.

        This is a simplified version for baseline. Full multi-turn episodes
        will be generated during RL training.

        Args:
            sample: ToolScale sample
            tool_name: Name of tool to use
            grader_fn: Function to check correctness (takes predicted, ground_truth)

        Returns:
            Episode with single turn
        """
        # Create episode
        episode = Episode(
            task_id=sample.task_id,
            initial_prompt=sample.question,
            ground_truth=sample.answer,
        )

        # Get cached telemetry profile
        task_hash = hash_task(sample.question)
        profile = self.cache.get_profile(tool_name, task_hash)

        if not profile:
            # No cached profile - create dummy profile
            profile = TelemetryProfile(
                tool_name=tool_name,
                task_hash=task_hash,
                avg_energy_joules=0.0,
                avg_power_watts=0.0,
                avg_latency_seconds=1.0,
                avg_cost_usd=0.0,
                avg_tokens=0,
            )

        # Create action and observation
        action = Action(
            thought=f"Use {tool_name} to answer the question",
            tool_name=tool_name,
            tool_prompt=sample.question,
            is_final_answer=True,
        )

        observation = Observation(
            content="[Simulated response]",  # Would be actual tool output
            telemetry=profile.sample(),  # Sample with noise
        )

        # Add step
        episode.add_step(action, observation)

        # Check correctness
        if grader_fn:
            episode.correct = grader_fn(episode.final_answer, sample.answer)
        else:
            # Default: use smart grader with numeric comparison and answer extraction
            episode.correct = grade_answer(episode.final_answer, sample.answer)

        return episode

    def build_batch(
        self,
        samples: List[ToolScaleSample],
        tool_name: str,
        grader_fn: Optional[callable] = None,
    ) -> List[Episode]:
        """Build episodes for a batch of samples.

        Args:
            samples: List of ToolScale samples
            tool_name: Name of tool to use
            grader_fn: Function to check correctness

        Returns:
            List of episodes
        """
        return [
            self.build_from_sample(sample, tool_name, grader_fn) for sample in samples
        ]


# Example usage
if __name__ == "__main__":
    from .telemetry_cache import TelemetryCache
    from .toolscale_loader import ToolScaleSample

    # Create cache
    cache = TelemetryCache("data/test_cache.db")

    # Create builder
    builder = EpisodeBuilder(cache)

    # Create sample
    sample = ToolScaleSample(
        task_id="test_1",
        question="What is 2 + 2?",
        answer="4",
    )

    # Build episode
    episode = builder.build_from_sample(sample, tool_name="calculator")

    print("Episode:")
    print(f"  Task: {episode.initial_prompt}")
    print(f"  Answer: {episode.final_answer}")
    print(f"  Ground truth: {episode.ground_truth}")
    print(f"  Correct: {episode.correct}")
    print(f"  Energy: {episode.total_energy_joules}J")
    print(f"  Latency: {episode.total_latency_seconds}s")
    print(f"  Cost: ${episode.total_cost_usd}")
    print(f"  Turns: {episode.num_turns()}")
