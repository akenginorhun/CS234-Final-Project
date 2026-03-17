"""Trajectory generator using Gemini as teacher model.

Generates SFT trajectories by having Gemini 3.0 Flash solve tasks using
available tools, while capturing real telemetry (energy, latency, cost).
"""

from __future__ import annotations

import re
import time
import uuid
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .episode_builder import grade_answer_llm as grade_answer
from .generalthought_loader import GeneralThoughtSample
from .agentdata_loader import AgentDataSample
from .mixed_dataset import UnifiedSample

from ..prompt_registry import build_system_prompt


# =============================================================================
# TRAJECTORY STATISTICS FOR LIVE MONITORING
# =============================================================================

# Tool categories for statistics tracking
TOOL_CATEGORY_MAP = {
    # Utility tools
    "calculator": "utility",
    "think": "utility",
    "code_interpreter": "utility",
    "web_search": "utility",
    # Local LLMs
    "ollama": "local_lm",
    # Cloud LLMs
    "openai": "cloud_lm",
    "anthropic": "cloud_lm",
    "gemini": "cloud_lm",
    # Specialists (via OpenRouter)
    "openrouter": "specialist",  # Default for OpenRouter
    # Self-hosted
    "vllm": "local_lm",
}

# OpenRouter specialist patterns
SPECIALIST_PATTERNS = ["math", "coder", "code"]


def _get_tool_category_for_stats(tool_name: str) -> str:
    """Get the category for statistics tracking."""
    # Exact match first
    if tool_name in TOOL_CATEGORY_MAP:
        return TOOL_CATEGORY_MAP[tool_name]

    # Check by prefix
    prefix = tool_name.split(":")[0] if ":" in tool_name else tool_name

    # Special handling for OpenRouter specialists
    if prefix == "openrouter":
        model_name = tool_name.lower()
        for pattern in SPECIALIST_PATTERNS:
            if pattern in model_name:
                return "specialist"
        return "cloud_lm"  # Generic OpenRouter = cloud LM

    return TOOL_CATEGORY_MAP.get(prefix, "other")


@dataclass
class TrajectoryStats:
    """Live statistics for trajectory generation.

    Tracks tool usage by category, success/failure rates, and timing.
    Thread-safe for parallel generation.

    Example:
        stats = TrajectoryStats(stats_interval=100)

        # During generation:
        stats.record_tool_call("calculator", success=True)
        stats.record_trajectory(success=True, turns=3)

        # Stats printed automatically every stats_interval samples
        # Or manually:
        stats.print_summary()
    """

    stats_interval: int = 100
    """Print summary every N trajectories"""

    log_file: Optional[str] = None
    """Optional log file path for persistent stats"""

    # Counters (thread-safe via lock)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Tool call counts by category
    tool_calls_by_category: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    """Counts: utility, local_lm, cloud_lm, specialist, other"""

    # Tool call counts by specific tool
    tool_calls_by_tool: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    """Counts per individual tool name"""

    # Success/failure by tool
    tool_success: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tool_failure: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Trajectory counts
    total_trajectories: int = 0
    successful_trajectories: int = 0
    failed_trajectories: int = 0

    # Timing
    total_turns: int = 0
    start_time: Optional[datetime] = None

    # Cost tracking
    total_cost_usd: float = 0.0
    total_energy_joules: float = 0.0

    def __post_init__(self):
        """Initialize start time."""
        self.start_time = datetime.now()
        # Ensure defaultdicts are initialized
        if not isinstance(self.tool_calls_by_category, defaultdict):
            self.tool_calls_by_category = defaultdict(int, self.tool_calls_by_category)
        if not isinstance(self.tool_calls_by_tool, defaultdict):
            self.tool_calls_by_tool = defaultdict(int, self.tool_calls_by_tool)
        if not isinstance(self.tool_success, defaultdict):
            self.tool_success = defaultdict(int, self.tool_success)
        if not isinstance(self.tool_failure, defaultdict):
            self.tool_failure = defaultdict(int, self.tool_failure)

    def record_tool_call(
        self,
        tool_name: str,
        success: bool = True,
        cost_usd: float = 0.0,
        energy_joules: float = 0.0,
    ):
        """Record a tool call.

        Args:
            tool_name: Name of tool called
            success: Whether the call succeeded
            cost_usd: Cost of the call
            energy_joules: Energy consumed
        """
        category = _get_tool_category_for_stats(tool_name)

        with self._lock:
            self.tool_calls_by_category[category] += 1
            self.tool_calls_by_tool[tool_name] += 1

            if success:
                self.tool_success[tool_name] += 1
            else:
                self.tool_failure[tool_name] += 1

            self.total_cost_usd += cost_usd
            self.total_energy_joules += energy_joules

    def record_trajectory(
        self,
        success: bool,
        turns: int,
        cost_usd: float = 0.0,
        energy_joules: float = 0.0,
    ):
        """Record a completed trajectory.

        Args:
            success: Whether trajectory was successful
            turns: Number of turns/steps
            cost_usd: Total cost
            energy_joules: Total energy
        """
        with self._lock:
            self.total_trajectories += 1
            self.total_turns += turns

            if success:
                self.successful_trajectories += 1
            else:
                self.failed_trajectories += 1

            # Check if we should print stats
            if self.stats_interval > 0 and self.total_trajectories % self.stats_interval == 0:
                self._print_stats_unlocked()

    def _print_stats_unlocked(self):
        """Print stats (must hold lock)."""
        elapsed = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        rate = self.total_trajectories / elapsed if elapsed > 0 else 0
        success_rate = self.successful_trajectories / self.total_trajectories if self.total_trajectories > 0 else 0
        avg_turns = self.total_turns / self.total_trajectories if self.total_trajectories > 0 else 0

        lines = [
            "",
            "=" * 70,
            f"[STATS @ {self.total_trajectories} trajectories] {datetime.now().strftime('%H:%M:%S')}",
            "=" * 70,
            f"Progress: {self.total_trajectories} total | {self.successful_trajectories} success ({success_rate:.1%}) | {rate:.1f}/min",
            f"Turns: {self.total_turns} total | {avg_turns:.1f} avg per trajectory",
            f"Cost: ${self.total_cost_usd:.4f} | Energy: {self.total_energy_joules:.2f}J",
            "",
            "Tool Calls by Category:",
        ]

        # Category breakdown
        for cat in ["utility", "local_lm", "cloud_lm", "specialist", "other"]:
            count = self.tool_calls_by_category.get(cat, 0)
            if count > 0:
                lines.append(f"  {cat:12} : {count:6}")

        # Top tools
        lines.append("")
        lines.append("Top Tools (by calls):")
        sorted_tools = sorted(self.tool_calls_by_tool.items(), key=lambda x: -x[1])[:10]
        for tool, count in sorted_tools:
            success = self.tool_success.get(tool, 0)
            failure = self.tool_failure.get(tool, 0)
            total = success + failure
            success_pct = success / total if total > 0 else 0
            lines.append(f"  {tool:35} : {count:5} calls ({success_pct:.0%} success)")

        lines.append("=" * 70)
        lines.append("")

        output = "\n".join(lines)
        print(output)

        # Log to file if configured
        if self.log_file:
            try:
                Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a") as f:
                    f.write(output + "\n")
            except Exception as e:
                print(f"Warning: Could not write to log file: {e}")

    def print_summary(self):
        """Print current statistics summary."""
        with self._lock:
            self._print_stats_unlocked()

    def get_summary_dict(self) -> Dict[str, Any]:
        """Get statistics as dictionary."""
        with self._lock:
            elapsed = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
            return {
                "total_trajectories": self.total_trajectories,
                "successful_trajectories": self.successful_trajectories,
                "failed_trajectories": self.failed_trajectories,
                "success_rate": self.successful_trajectories / self.total_trajectories if self.total_trajectories > 0 else 0,
                "total_turns": self.total_turns,
                "avg_turns": self.total_turns / self.total_trajectories if self.total_trajectories > 0 else 0,
                "total_cost_usd": self.total_cost_usd,
                "total_energy_joules": self.total_energy_joules,
                "elapsed_seconds": elapsed,
                "rate_per_minute": self.total_trajectories / elapsed * 60 if elapsed > 0 else 0,
                "tool_calls_by_category": dict(self.tool_calls_by_category),
                "tool_calls_by_tool": dict(self.tool_calls_by_tool),
            }


# =============================================================================
# TRAJECTORY STATISTICS FOR LIVE MONITORING
# =============================================================================

# Tool categories for statistics tracking
TOOL_CATEGORY_MAP = {
    # Utility tools
    "calculator": "utility",
    "think": "utility",
    "code_interpreter": "utility",
    "web_search": "utility",
    # Local LLMs
    "ollama": "local_lm",
    # Cloud LLMs
    "openai": "cloud_lm",
    "anthropic": "cloud_lm",
    "gemini": "cloud_lm",
    # Specialists (via OpenRouter)
    "openrouter": "specialist",  # Default for OpenRouter
    # Self-hosted
    "vllm": "local_lm",
}

# OpenRouter specialist patterns
SPECIALIST_PATTERNS = ["math", "coder", "code"]


def _get_tool_category_for_stats(tool_name: str) -> str:
    """Get the category for statistics tracking."""
    # Exact match first
    if tool_name in TOOL_CATEGORY_MAP:
        return TOOL_CATEGORY_MAP[tool_name]

    # Check by prefix
    prefix = tool_name.split(":")[0] if ":" in tool_name else tool_name

    # Special handling for OpenRouter specialists
    if prefix == "openrouter":
        model_name = tool_name.lower()
        for pattern in SPECIALIST_PATTERNS:
            if pattern in model_name:
                return "specialist"
        return "cloud_lm"  # Generic OpenRouter = cloud LM

    return TOOL_CATEGORY_MAP.get(prefix, "other")


@dataclass
class TrajectoryStats:
    """Live statistics for trajectory generation.

    Tracks tool usage by category, success/failure rates, and timing.
    Thread-safe for parallel generation.

    Example:
        stats = TrajectoryStats(stats_interval=100)

        # During generation:
        stats.record_tool_call("calculator", success=True)
        stats.record_trajectory(success=True, turns=3)

        # Stats printed automatically every stats_interval samples
        # Or manually:
        stats.print_summary()
    """

    stats_interval: int = 100
    """Print summary every N trajectories"""

    log_file: Optional[str] = None
    """Optional log file path for persistent stats"""

    # Counters (thread-safe via lock)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Tool call counts by category
    tool_calls_by_category: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    """Counts: utility, local_lm, cloud_lm, specialist, other"""

    # Tool call counts by specific tool
    tool_calls_by_tool: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    """Counts per individual tool name"""

    # Success/failure by tool
    tool_success: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tool_failure: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Trajectory counts
    total_trajectories: int = 0
    successful_trajectories: int = 0
    failed_trajectories: int = 0

    # Timing
    total_turns: int = 0
    start_time: Optional[datetime] = None

    # Cost tracking
    total_cost_usd: float = 0.0
    total_energy_joules: float = 0.0

    def __post_init__(self):
        """Initialize start time."""
        self.start_time = datetime.now()
        # Ensure defaultdicts are initialized
        if not isinstance(self.tool_calls_by_category, defaultdict):
            self.tool_calls_by_category = defaultdict(int, self.tool_calls_by_category)
        if not isinstance(self.tool_calls_by_tool, defaultdict):
            self.tool_calls_by_tool = defaultdict(int, self.tool_calls_by_tool)
        if not isinstance(self.tool_success, defaultdict):
            self.tool_success = defaultdict(int, self.tool_success)
        if not isinstance(self.tool_failure, defaultdict):
            self.tool_failure = defaultdict(int, self.tool_failure)

    def record_tool_call(
        self,
        tool_name: str,
        success: bool = True,
        cost_usd: float = 0.0,
        energy_joules: float = 0.0,
    ):
        """Record a tool call.

        Args:
            tool_name: Name of tool called
            success: Whether the call succeeded
            cost_usd: Cost of the call
            energy_joules: Energy consumed
        """
        category = _get_tool_category_for_stats(tool_name)

        with self._lock:
            self.tool_calls_by_category[category] += 1
            self.tool_calls_by_tool[tool_name] += 1

            if success:
                self.tool_success[tool_name] += 1
            else:
                self.tool_failure[tool_name] += 1

            self.total_cost_usd += cost_usd
            self.total_energy_joules += energy_joules

    def record_trajectory(
        self,
        success: bool,
        turns: int,
        cost_usd: float = 0.0,
        energy_joules: float = 0.0,
    ):
        """Record a completed trajectory.

        Args:
            success: Whether trajectory was successful
            turns: Number of turns/steps
            cost_usd: Total cost
            energy_joules: Total energy
        """
        with self._lock:
            self.total_trajectories += 1
            self.total_turns += turns

            if success:
                self.successful_trajectories += 1
            else:
                self.failed_trajectories += 1

            # Check if we should print stats
            if self.stats_interval > 0 and self.total_trajectories % self.stats_interval == 0:
                self._print_stats_unlocked()

    def _print_stats_unlocked(self):
        """Print stats (must hold lock)."""
        elapsed = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        rate = self.total_trajectories / elapsed if elapsed > 0 else 0
        success_rate = self.successful_trajectories / self.total_trajectories if self.total_trajectories > 0 else 0
        avg_turns = self.total_turns / self.total_trajectories if self.total_trajectories > 0 else 0

        lines = [
            "",
            "=" * 70,
            f"[STATS @ {self.total_trajectories} trajectories] {datetime.now().strftime('%H:%M:%S')}",
            "=" * 70,
            f"Progress: {self.total_trajectories} total | {self.successful_trajectories} success ({success_rate:.1%}) | {rate:.1f}/min",
            f"Turns: {self.total_turns} total | {avg_turns:.1f} avg per trajectory",
            f"Cost: ${self.total_cost_usd:.4f} | Energy: {self.total_energy_joules:.2f}J",
            "",
            "Tool Calls by Category:",
        ]

        # Category breakdown
        for cat in ["utility", "local_lm", "cloud_lm", "specialist", "other"]:
            count = self.tool_calls_by_category.get(cat, 0)
            if count > 0:
                lines.append(f"  {cat:12} : {count:6}")

        # Top tools
        lines.append("")
        lines.append("Top Tools (by calls):")
        sorted_tools = sorted(self.tool_calls_by_tool.items(), key=lambda x: -x[1])[:10]
        for tool, count in sorted_tools:
            success = self.tool_success.get(tool, 0)
            failure = self.tool_failure.get(tool, 0)
            total = success + failure
            success_pct = success / total if total > 0 else 0
            lines.append(f"  {tool:35} : {count:5} calls ({success_pct:.0%} success)")

        lines.append("=" * 70)
        lines.append("")

        output = "\n".join(lines)
        print(output)

        # Log to file if configured
        if self.log_file:
            try:
                Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a") as f:
                    f.write(output + "\n")
            except Exception as e:
                print(f"Warning: Could not write to log file: {e}")

    def print_summary(self):
        """Print current statistics summary."""
        with self._lock:
            self._print_stats_unlocked()

    def get_summary_dict(self) -> Dict[str, Any]:
        """Get statistics as dictionary."""
        with self._lock:
            elapsed = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
            return {
                "total_trajectories": self.total_trajectories,
                "successful_trajectories": self.successful_trajectories,
                "failed_trajectories": self.failed_trajectories,
                "success_rate": self.successful_trajectories / self.total_trajectories if self.total_trajectories > 0 else 0,
                "total_turns": self.total_turns,
                "avg_turns": self.total_turns / self.total_trajectories if self.total_trajectories > 0 else 0,
                "total_cost_usd": self.total_cost_usd,
                "total_energy_joules": self.total_energy_joules,
                "elapsed_seconds": elapsed,
                "rate_per_minute": self.total_trajectories / elapsed * 60 if elapsed > 0 else 0,
                "tool_calls_by_category": dict(self.tool_calls_by_category),
                "tool_calls_by_tool": dict(self.tool_calls_by_tool),
            }


@dataclass
class TrajectoryStep:
    """Single step in a trajectory."""

    turn: int
    """Step number (0-indexed)"""

    thought: str
    """Reasoning about what to do next"""

    tool_name: str
    """Selected tool"""

    tool_prompt: str
    """Input sent to tool"""

    tool_response: str
    """Response from tool"""

    is_final_answer: bool
    """Whether this step provides final answer"""

    # Telemetry captured during execution
    energy_joules: float = 0.0
    latency_seconds: float = 0.0
    cost_usd: float = 0.0
    tokens: Dict[str, int] = field(default_factory=dict)


@dataclass
class Trajectory:
    """Complete trajectory with ground truth and metrics."""

    trajectory_id: str
    """Unique identifier"""

    task_prompt: str
    """Original task/question"""

    ground_truth: str
    """Expected answer"""

    steps: List[TrajectoryStep]
    """Sequence of steps taken"""

    final_answer: Optional[str]
    """Final answer produced"""

    success: bool
    """Whether final answer matches ground truth"""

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
    system_prompt: str = ""
    """System prompt used during generation"""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def compute_totals(self):
        """Compute aggregate metrics from steps."""
        self.total_energy_joules = sum(s.energy_joules for s in self.steps)
        self.total_latency_seconds = sum(s.latency_seconds for s in self.steps)
        self.total_cost_usd = sum(s.cost_usd for s in self.steps)
        self.total_tokens = sum(s.tokens.get("total_tokens", 0) for s in self.steps)
        self.num_turns = len(self.steps)
        self.tools_used = list(set(s.tool_name for s in self.steps if s.tool_name != "final_answer"))


class TrajectoryGenerator:
    """Generate SFT trajectories using Gemini as teacher model.

    Example:
        generator = TrajectoryGenerator(
            teacher_model="gemini-3-flash-preview",
            available_tools=["calculator", "think", "code_interpreter"],
        )

        trajectory = generator.generate_trajectory(
            task="What is 15 * 7 + 23?",
            ground_truth="128",
        )

        print(f"Success: {trajectory.success}")
        print(f"Steps: {trajectory.num_turns}")
        print(f"Energy: {trajectory.total_energy_joules}J")

    With live statistics monitoring:
        stats = TrajectoryStats(stats_interval=100, log_file="stats.log")
        generator = TrajectoryGenerator(
            teacher_model="vllm:moonshotai/Moonlight-16B-A3B-Instruct@8000",
            available_tools=[...],
            stats=stats,
        )
        # Stats will be printed every 100 trajectories
    """

    def __init__(
        self,
        teacher_model: str = "gemini-3-flash-preview",
        available_tools: Optional[List[str]] = None,
        max_turns: int = 10,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        traces_per_query: int = 2,
        max_attempts: int = 3,
        telemetry_collector: Optional[Any] = None,
        include_failures: bool = True,
        code_isolation: Optional[str] = "auto",
        stats: Optional[TrajectoryStats] = None,
        stats_interval: int = 0,
        stats_log_file: Optional[str] = None,
    ):
        """Initialize trajectory generator.

        Args:
            teacher_model: Gemini model to use as teacher
            available_tools: List of available tool names
            max_turns: Maximum turns per trajectory
            temperature: Temperature for teacher model
            max_tokens: Maximum tokens for generation
            traces_per_query: Number of traces to generate per query
            max_attempts: Maximum attempts per trace before giving up
            telemetry_collector: Energy monitor collector
            include_failures: Whether to include failed trajectories
            code_isolation: Isolation mode for code_interpreter tool.
                Options: None (no isolation), "bubblewrap", or "auto" (default).
                "auto" uses bubblewrap if available, otherwise falls back to direct execution.
            stats: Optional TrajectoryStats instance for live monitoring
            stats_interval: Create TrajectoryStats with this interval if stats not provided
            stats_log_file: Log file for stats (only used if creating new TrajectoryStats)
        """
        self.teacher_model = teacher_model
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.traces_per_query = traces_per_query
        self.max_attempts = max_attempts
        self.telemetry_collector = telemetry_collector
        self.include_failures = include_failures
        self.code_isolation = code_isolation

        # Initialize stats tracking
        if stats is not None:
            self.stats = stats
        elif stats_interval > 0:
            self.stats = TrajectoryStats(
                stats_interval=stats_interval,
                log_file=stats_log_file,
            )
        else:
            self.stats = None

        # Default tools if not specified
        if available_tools is None:
            available_tools = [
                "calculator",
                "think",
                "code_interpreter",
                "web_search",
            ]
        self.available_tools = available_tools

        # Initialize MCP servers
        self.mcp_tools = self._init_mcp_tools()

        # Initialize teacher model
        self.teacher = self._init_teacher()

        # Build system prompt with tool descriptions (will be saved in SFT data)
        self.system_prompt = self._build_system_prompt()

    def _init_teacher(self):
        """Initialize the teacher model (supports Gemini, OpenRouter, OpenAI)."""
        if self.teacher_model.startswith("openrouter:"):
            from agents.mcp.openrouter_server import OpenRouterMCPServer
            model_name = self.teacher_model.split(":", 1)[1]
            return OpenRouterMCPServer(
                model_name=model_name,
                telemetry_collector=self.telemetry_collector,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        elif self.teacher_model.startswith("openai:"):
            from agents.mcp.openai_server import OpenAIMCPServer
            model_name = self.teacher_model.split(":", 1)[1]
            return OpenAIMCPServer(
                model_name=model_name,
                telemetry_collector=self.telemetry_collector,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        elif self.teacher_model.startswith("anthropic:"):
            from agents.mcp.anthropic_server import AnthropicMCPServer
            model_name = self.teacher_model.split(":", 1)[1]
            return AnthropicMCPServer(
                model_name=model_name,
                telemetry_collector=self.telemetry_collector,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        elif self.teacher_model.startswith("vllm:"):
            from agents.mcp.vllm_server import VLLMMCPServer
            model_name = self.teacher_model.split(":", 1)[1]
            # Support port specification: vllm:model@port or vllm:model (default 8000)
            if "@" in model_name:
                model_name, port = model_name.rsplit("@", 1)
                vllm_url = f"http://localhost:{port}"
            else:
                vllm_url = "http://localhost:8000"
            return VLLMMCPServer(
                model_name=model_name,
                vllm_url=vllm_url,
                telemetry_collector=self.telemetry_collector,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        else:
            # Default to Gemini
            from agents.mcp.gemini_server import GeminiMCPServer
            return GeminiMCPServer(
                model_name=self.teacher_model,
                telemetry_collector=self.telemetry_collector,
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            )

    def _init_mcp_tools(self) -> Dict[str, Any]:
        """Initialize MCP tool servers."""
        mcp_tools = {}

        for tool_name in self.available_tools:
            try:
                if tool_name == "calculator":
                    from agents.mcp.tool_server import CalculatorServer
                    mcp_tools[tool_name] = CalculatorServer(self.telemetry_collector)

                elif tool_name == "think":
                    from agents.mcp.tool_server import ThinkServer
                    mcp_tools[tool_name] = ThinkServer(self.telemetry_collector)

                elif tool_name == "code_interpreter":
                    from agents.mcp.tool_server import CodeInterpreterServer
                    mcp_tools[tool_name] = CodeInterpreterServer(
                        telemetry_collector=self.telemetry_collector,
                        isolation=self.code_isolation,
                    )

                elif tool_name == "web_search":
                    from agents.mcp.tool_server import WebSearchServer
                    mcp_tools[tool_name] = WebSearchServer(
                        telemetry_collector=self.telemetry_collector
                    )

                elif tool_name.startswith("ollama:"):
                    from agents.mcp.ollama_server import OllamaMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = OllamaMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                elif tool_name.startswith("openai:"):
                    from agents.mcp.openai_server import OpenAIMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = OpenAIMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                elif tool_name.startswith("anthropic:"):
                    from agents.mcp.anthropic_server import AnthropicMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = AnthropicMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                elif tool_name.startswith("gemini:"):
                    from agents.mcp.gemini_server import GeminiMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = GeminiMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                elif tool_name.startswith("vllm:"):
                    from agents.mcp.vllm_server import VLLMMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = VLLMMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                elif tool_name.startswith("openrouter:"):
                    from agents.mcp.openrouter_server import OpenRouterMCPServer
                    model_name = tool_name.split(":", 1)[1]
                    mcp_tools[tool_name] = OpenRouterMCPServer(
                        model_name=model_name,
                        telemetry_collector=self.telemetry_collector,
                    )

                else:
                    print(f"Warning: Unknown tool type '{tool_name}', skipping")

            except ImportError as e:
                print(f"Warning: Could not import tool '{tool_name}': {e}")
            except Exception as e:
                print(f"Warning: Could not initialize tool '{tool_name}': {e}")

        return mcp_tools

    def _build_system_prompt(self) -> str:
        """Build the system prompt with tool descriptions."""
        return build_system_prompt(self.available_tools)


    def _build_teacher_prompt(self, task: str, history: List[TrajectoryStep]) -> str:
        """Build the prompt for the teacher model.

        Args:
            task: Original task
            history: Previous steps in trajectory

        Returns:
            Formatted prompt string
        """
        system = self.system_prompt

        # Build conversation history
        conversation = [f"Task: {task}"]

        for step in history:
            conversation.append(f"\nTHOUGHT: {step.thought}")
            conversation.append(f"TOOL: {step.tool_name}")
            conversation.append(f"INPUT: {step.tool_prompt}")
            conversation.append(f"OBSERVATION: {step.tool_response}")

        conversation.append("\nWhat is your next step?")

        return system + "\n\n" + "\n".join(conversation)

    def _parse_teacher_response(self, response: str) -> Tuple[str, str, str, bool]:
        """Parse teacher response into thought, tool, input, and is_final.

        Args:
            response: Raw response from teacher model

        Returns:
            (thought, tool_name, tool_input, is_final_answer)
        """
        # Strip <think>...</think> blocks (some models like GLM output thinking before response)
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        # Also handle unclosed think tags (take content after </think>)
        response = re.sub(r".*</think>", "", response, flags=re.DOTALL)
        response = response.strip()
        
        thought = ""
        tool_name = ""
        tool_input = ""
        is_final = False

        # Extract THOUGHT
        thought_match = re.search(r"THOUGHT:\s*(.+?)(?=\n(?:TOOL|FINAL_ANSWER)|$)", response, re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Check for FINAL_ANSWER - capture everything after it (multi-line answers)
        final_match = re.search(r"FINAL_ANSWER:\s*(.+)", response, re.DOTALL | re.IGNORECASE)
        if final_match:
            is_final = True
            tool_name = "final_answer"
            tool_input = final_match.group(1).strip()
            return thought, tool_name, tool_input, is_final

        # Extract TOOL
        tool_match = re.search(r"TOOL:\s*(\S+)", response, re.IGNORECASE)
        if tool_match:
            tool_name = tool_match.group(1).strip()

        # Extract INPUT
        input_match = re.search(r"INPUT:\s*(.+?)(?=\n(?:THOUGHT|TOOL)|$)", response, re.DOTALL | re.IGNORECASE)
        if input_match:
            tool_input = input_match.group(1).strip()

        # Fallback: If model didn't follow format but gave a direct answer, treat as "think" tool
        if not tool_name and not is_final and response:
            # Model started answering directly instead of using THOUGHT:/TOOL:/INPUT: format
            # Use the response as a "think" tool output
            tool_name = "think"
            tool_input = response
            thought = "Model answered directly, using think tool to capture reasoning"

        return thought, tool_name, tool_input, is_final

    def _correct_tool_name(self, raw_name: str) -> str:
        """Correct common tool name errors from the teacher model.

        Handles: missing prefix, wrong prefix, truncated names, hallucinated
        provider prefixes (e.g. 'openrouter:claude-opus-4-5-20251101' should be
        'anthropic:claude-opus-4-5-20251101').
        """
        if raw_name in self.mcp_tools or raw_name == "final_answer":
            return raw_name

        candidates = list(self.mcp_tools.keys())

        # 1. Check if raw_name is a suffix of any registered tool
        #    e.g. "gpt-oss-20b" -> "openrouter:openai/gpt-oss-20b"
        for c in candidates:
            if c.endswith(raw_name) or c.endswith(":" + raw_name) or c.endswith("/" + raw_name):
                return c

        # 2. Check if model part (after /) matches any registered tool
        #    e.g. "openai/gpt-oss-20b" -> "openrouter:openai/gpt-oss-20b"
        if "/" in raw_name:
            model_part = raw_name.split("/", 1)[-1]  # e.g. "gpt-oss-20b"
            for c in candidates:
                if model_part in c:
                    return c

        # 3. Strip prefix and try matching the model name against all registered tools
        #    e.g. "openrouter:claude-opus-4-5-20251101" -> "anthropic:claude-opus-4-5-20251101"
        if ":" in raw_name:
            _, model = raw_name.split(":", 1)
            # Exact suffix match on model part
            for c in candidates:
                if ":" in c and c.split(":", 1)[1] == model:
                    return c
            # Partial match: model name contained in candidate
            for c in candidates:
                if model in c:
                    return c

        # 4. Best-effort substring match on the whole raw_name
        #    e.g. "claude-sonnet-4-5" -> "anthropic:claude-sonnet-4-5-20250929"
        for c in candidates:
            if raw_name in c or c in raw_name:
                return c

        return raw_name  # no match found, return as-is

    def _execute_tool(self, tool_name: str, tool_input: str) -> Tuple[str, float, float, float, Dict[str, int]]:
        """Execute a tool and return response with telemetry.

        Args:
            tool_name: Name of tool to execute
            tool_input: Input for the tool

        Returns:
            (response, energy_joules, latency_seconds, cost_usd, tokens)
        """
        if tool_name == "final_answer":
            # Final answer is just the input itself
            return tool_input, 0.0, 0.0, 0.0, {}

        if tool_name not in self.mcp_tools:
            return f"Error: Tool '{tool_name}' not available", 0.0, 0.0, 0.0, {}

        try:
            tool = self.mcp_tools[tool_name]
            result = tool.execute(tool_input)

            # Extract telemetry
            energy = 0.0
            if result.telemetry_samples:
                energy_readings = [
                    getattr(s, 'energy_joules', 0) or getattr(getattr(s, 'reading', None), 'energy_joules', 0) or 0
                    for s in result.telemetry_samples
                ]
                energy = sum(energy_readings)

            return (
                result.content,
                energy,
                result.latency_seconds,
                result.cost_usd or 0.0,
                result.usage,
            )

        except Exception as e:
            return f"Error executing tool: {e}", 0.0, 0.0, 0.0, {}

    def generate_trajectory(
        self,
        task: str,
        ground_truth: str,
        source_dataset: str = "",
        source_task_id: str = "",
        category: Optional[str] = None,
    ) -> Trajectory:
        """Generate a single trajectory for a task.

        Args:
            task: The task/question to solve
            ground_truth: Expected answer
            source_dataset: Name of source dataset
            source_task_id: Original task ID
            category: Task category

        Returns:
            Trajectory with steps and metrics
        """
        trajectory_id = f"traj_{uuid.uuid4().hex[:8]}"
        steps: List[TrajectoryStep] = []
        final_answer: Optional[str] = None

        # Teacher model telemetry accumulator
        teacher_energy = 0.0
        teacher_latency = 0.0
        teacher_cost = 0.0
        teacher_tokens = 0

        for turn in range(self.max_turns):
            # Build prompt for teacher
            prompt = self._build_teacher_prompt(task, steps)

            # Get teacher's next action
            try:
                teacher_result = self.teacher.execute(prompt)
                teacher_energy += sum(
                    getattr(s, 'energy_joules', 0) or 0
                    for s in teacher_result.telemetry_samples
                ) if teacher_result.telemetry_samples else 0
                teacher_latency += teacher_result.latency_seconds
                teacher_cost += teacher_result.cost_usd or 0
                teacher_tokens += teacher_result.usage.get("total_tokens", 0)
            except Exception as e:
                print(f"Error calling teacher model: {e}")
                break

            # Check for empty response
            if not teacher_result.content:
                print(f"Warning: Teacher returned empty response at turn {turn}, breaking")
                break
            
            # Check for error responses (e.g., timeout, connection errors)
            if teacher_result.content.startswith("Error:"):
                print(f"Warning: Teacher returned error at turn {turn}: {teacher_result.content[:200]}")
                break

            # Parse response
            thought, tool_name, tool_input, is_final = self._parse_teacher_response(
                teacher_result.content
            )

            # Correct tool name before execution (handles common teacher errors)
            if not is_final and tool_name:
                tool_name = self._correct_tool_name(tool_name)

            # Execute tool
            tool_response, tool_energy, tool_latency, tool_cost, tool_tokens = self._execute_tool(
                tool_name, tool_input
            )

            # Record tool call in stats
            if self.stats is not None and tool_name != "final_answer":
                tool_success = not tool_response.startswith("Error")
                self.stats.record_tool_call(
                    tool_name=tool_name,
                    success=tool_success,
                    cost_usd=tool_cost,
                    energy_joules=tool_energy,
                )

            # Create step
            step = TrajectoryStep(
                turn=turn,
                thought=thought,
                tool_name=tool_name,
                tool_prompt=tool_input,
                tool_response=tool_response,
                is_final_answer=is_final,
                energy_joules=tool_energy,
                latency_seconds=tool_latency,
                cost_usd=tool_cost,
                tokens=tool_tokens,
            )
            steps.append(step)

            if is_final:
                final_answer = tool_input
                break

            # Safety check: if no valid tool selected, break
            if not tool_name:
                print(f"Warning: No tool selected at turn {turn}, breaking. Response preview: {teacher_result.content[:200] if teacher_result.content else 'empty'}...")
                break

        # Grade answer
        success = grade_answer(final_answer or "", ground_truth) if final_answer else False

        # Build trajectory
        trajectory = Trajectory(
            trajectory_id=trajectory_id,
            task_prompt=task,
            ground_truth=ground_truth,
            steps=steps,
            final_answer=final_answer,
            success=success,
            source_dataset=source_dataset,
            source_task_id=source_task_id,
            category=category,
            teacher_model=self.teacher_model,
            system_prompt=self.system_prompt,
            metadata={
                "teacher_energy_joules": teacher_energy,
                "teacher_latency_seconds": teacher_latency,
                "teacher_cost_usd": teacher_cost,
                "teacher_tokens": teacher_tokens,
            },
        )

        # Compute totals
        trajectory.compute_totals()

        # Add teacher costs to totals
        trajectory.total_energy_joules += teacher_energy
        trajectory.total_latency_seconds += teacher_latency
        trajectory.total_cost_usd += teacher_cost
        trajectory.total_tokens += teacher_tokens

        # Record trajectory completion in stats
        if self.stats is not None:
            self.stats.record_trajectory(
                success=success,
                turns=len(steps),
                cost_usd=trajectory.total_cost_usd,
                energy_joules=trajectory.total_energy_joules,
            )

        return trajectory

    def generate_trajectory_safe(
        self,
        task: str,
        ground_truth: str,
        **kwargs,
    ) -> Optional[Trajectory]:
        """Generate trajectory with error handling.

        Args:
            task: Task to solve
            ground_truth: Expected answer
            **kwargs: Additional arguments for generate_trajectory

        Returns:
            Trajectory or None if generation failed
        """
        try:
            return self.generate_trajectory(task, ground_truth, **kwargs)
        except Exception as e:
            print(f"Error generating trajectory: {e}")

            if self.include_failures:
                return Trajectory(
                    trajectory_id=f"failed_{uuid.uuid4().hex[:8]}",
                    task_prompt=task,
                    ground_truth=ground_truth,
                    steps=[],
                    final_answer=None,
                    success=False,
                    system_prompt=self.system_prompt,
                    metadata={"error": str(e)},
                )
            return None

    def generate_batch(
        self,
        samples: List[Any],
        max_workers: int = 4,
        progress_callback: Optional[Callable[[int, int, Optional["Trajectory"]], None]] = None,
    ) -> List[Trajectory]:
        """Generate trajectories for a batch of samples.

        Args:
            samples: List of samples (UnifiedSample, GeneralThoughtSample, etc.)
            max_workers: Number of parallel workers
            progress_callback: Optional callback(completed, total, trajectory) for progress.
                               trajectory is the just-completed trajectory (or None if failed).

        Returns:
            List of generated trajectories
        """
        trajectories: List[Trajectory] = []
        total = len(samples)

        def process_sample(sample) -> Optional[Trajectory]:
            # Extract fields from different sample types
            if hasattr(sample, 'question'):
                task = sample.question
            else:
                task = str(sample)

            if hasattr(sample, 'answer'):
                ground_truth = sample.answer
            else:
                ground_truth = ""

            source_dataset = getattr(sample, 'source', '') or getattr(sample, 'source_dataset', '')
            source_task_id = getattr(sample, 'task_id', '') or ''
            category = getattr(sample, 'category', None)

            return self.generate_trajectory_safe(
                task=task,
                ground_truth=ground_truth,
                source_dataset=source_dataset,
                source_task_id=source_task_id,
                category=category,
            )

        if max_workers == 1:
            # Sequential execution
            for i, sample in enumerate(samples):
                traj = process_sample(sample)
                if traj:
                    trajectories.append(traj)
                if progress_callback:
                    progress_callback(i + 1, total, traj)
        else:
            # Parallel execution
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_sample, s): i for i, s in enumerate(samples)}

                completed = 0
                for future in as_completed(futures):
                    traj = future.result()
                    if traj:
                        trajectories.append(traj)
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, total, traj)

        return trajectories

    def iter_trajectories(
        self,
        samples: Iterator[Any],
        batch_size: int = 10,
    ) -> Iterator[Trajectory]:
        """Generate trajectories lazily from an iterator.

        Args:
            samples: Iterator of samples
            batch_size: Process in batches of this size

        Yields:
            Generated trajectories
        """
        batch = []
        for sample in samples:
            batch.append(sample)
            if len(batch) >= batch_size:
                for traj in self.generate_batch(batch, max_workers=1):
                    yield traj
                batch = []

        # Process remaining
        if batch:
            for traj in self.generate_batch(batch, max_workers=1):
                yield traj
