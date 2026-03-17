"""Telemetry cache for fast RL training.

During training, we use cached telemetry profiles instead of real-time execution
(100-1000x speedup). During evaluation, we use real-time telemetry for accuracy.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np


@dataclass
class TelemetryProfile:
    """Cached telemetry profile for a tool-task pair."""

    tool_name: str
    """Name of the tool/model"""

    task_hash: str
    """Hash of the task/prompt"""

    avg_energy_joules: float
    """Average energy consumption"""

    avg_power_watts: float
    """Average power usage"""

    avg_latency_seconds: float
    """Average latency"""

    avg_cost_usd: float
    """Average cost (for cloud APIs)"""

    avg_tokens: int
    """Average total tokens"""

    stddev_energy: float = 0.0
    """Standard deviation of energy"""

    stddev_latency: float = 0.0
    """Standard deviation of latency"""

    num_samples: int = 1
    """Number of profiling runs averaged"""

    num_forward_passes: int = 1
    """Number of forward passes (LLM calls) for this tool execution"""

    metadata: Optional[Dict] = None
    """Additional metadata"""

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def sample(self) -> TelemetryProfile:
        """Sample from profile with noise (for training diversity).

        Returns:
            TelemetryProfile with sampled values (Gaussian noise)
        """
        return TelemetryProfile(
            tool_name=self.tool_name,
            task_hash=self.task_hash,
            avg_energy_joules=max(
                0.0, np.random.normal(self.avg_energy_joules, self.stddev_energy)
            ),
            avg_power_watts=max(
                0.0, np.random.normal(self.avg_power_watts, 0.1 * self.avg_power_watts)
            ),
            avg_latency_seconds=max(
                0.0, np.random.normal(self.avg_latency_seconds, self.stddev_latency)
            ),
            avg_cost_usd=self.avg_cost_usd,  # Cost is deterministic
            avg_tokens=self.avg_tokens,
            num_samples=1,
            num_forward_passes=self.num_forward_passes,  # Forward passes preserved
            metadata=self.metadata,
        )


class TelemetryCache:
    """SQLite-based cache for telemetry profiles.

    Example:
        cache = TelemetryCache("data/telemetry_cache.db")

        # Save profile
        profile = TelemetryProfile(
            tool_name="ollama:llama3.2:1b",
            task_hash=hash_task("What is 2+2?"),
            avg_energy_joules=15.5,
            avg_power_watts=125.0,
            avg_latency_seconds=0.8,
            avg_cost_usd=0.0,
            avg_tokens=50,
        )
        cache.save_profile(profile)

        # Retrieve profile
        cached = cache.get_profile("ollama:llama3.2:1b", hash_task("What is 2+2?"))
        print(cached.avg_energy_joules)  # 15.5
    """

    def __init__(self, cache_path: str | Path):
        """Initialize telemetry cache.

        Args:
            cache_path: Path to SQLite database file
        """
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize database
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database schema."""
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_profiles (
                tool_name TEXT NOT NULL,
                task_hash TEXT NOT NULL,
                avg_energy_joules REAL NOT NULL,
                avg_power_watts REAL NOT NULL,
                avg_latency_seconds REAL NOT NULL,
                avg_cost_usd REAL NOT NULL,
                avg_tokens INTEGER NOT NULL,
                stddev_energy REAL DEFAULT 0.0,
                stddev_latency REAL DEFAULT 0.0,
                num_samples INTEGER DEFAULT 1,
                num_forward_passes INTEGER DEFAULT 1,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (tool_name, task_hash)
            )
            """
        )

        # Index for fast lookups
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_tool_name
            ON telemetry_profiles(tool_name)
            """
        )

        # Migration: Add num_forward_passes column to existing tables
        try:
            cursor.execute(
                """
                ALTER TABLE telemetry_profiles
                ADD COLUMN num_forward_passes INTEGER DEFAULT 1
                """
            )
        except sqlite3.OperationalError:
            # Column already exists, ignore
            pass

        conn.commit()
        conn.close()

    def save_profile(self, profile: TelemetryProfile):
        """Save telemetry profile to cache.

        If a profile already exists for this tool-task pair, it will be updated
        with running averages.

        Args:
            profile: TelemetryProfile to save
        """
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        # Check if profile exists
        cursor.execute(
            """
            SELECT avg_energy_joules, avg_latency_seconds, num_samples
            FROM telemetry_profiles
            WHERE tool_name = ? AND task_hash = ?
            """,
            (profile.tool_name, profile.task_hash),
        )
        existing = cursor.fetchone()

        if existing:
            # Update with running average
            old_energy, old_latency, old_count = existing
            new_count = old_count + profile.num_samples

            # Compute new averages
            new_energy = (
                old_energy * old_count + profile.avg_energy_joules * profile.num_samples
            ) / new_count
            new_latency = (
                old_latency * old_count
                + profile.avg_latency_seconds * profile.num_samples
            ) / new_count

            # Update stddev (simplified: use max of old and new)
            new_stddev_energy = max(profile.stddev_energy, 0.1 * new_energy)
            new_stddev_latency = max(profile.stddev_latency, 0.1 * new_latency)

            cursor.execute(
                """
                UPDATE telemetry_profiles
                SET avg_energy_joules = ?,
                    avg_latency_seconds = ?,
                    stddev_energy = ?,
                    stddev_latency = ?,
                    num_samples = ?
                WHERE tool_name = ? AND task_hash = ?
                """,
                (
                    new_energy,
                    new_latency,
                    new_stddev_energy,
                    new_stddev_latency,
                    new_count,
                    profile.tool_name,
                    profile.task_hash,
                ),
            )
        else:
            # Insert new profile
            cursor.execute(
                """
                INSERT INTO telemetry_profiles
                (tool_name, task_hash, avg_energy_joules, avg_power_watts,
                 avg_latency_seconds, avg_cost_usd, avg_tokens,
                 stddev_energy, stddev_latency, num_samples, num_forward_passes, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.tool_name,
                    profile.task_hash,
                    profile.avg_energy_joules,
                    profile.avg_power_watts,
                    profile.avg_latency_seconds,
                    profile.avg_cost_usd,
                    profile.avg_tokens,
                    profile.stddev_energy,
                    profile.stddev_latency,
                    profile.num_samples,
                    profile.num_forward_passes,
                    json.dumps(profile.metadata) if profile.metadata else None,
                ),
            )

        conn.commit()
        conn.close()

    def get_profile(
        self, tool_name: str, task_hash: str
    ) -> Optional[TelemetryProfile]:
        """Retrieve telemetry profile from cache.

        Args:
            tool_name: Name of tool/model
            task_hash: Hash of task/prompt

        Returns:
            TelemetryProfile if found, None otherwise
        """
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT tool_name, task_hash, avg_energy_joules, avg_power_watts,
                   avg_latency_seconds, avg_cost_usd, avg_tokens,
                   stddev_energy, stddev_latency, num_samples, num_forward_passes, metadata
            FROM telemetry_profiles
            WHERE tool_name = ? AND task_hash = ?
            """,
            (tool_name, task_hash),
        )

        row = cursor.fetchone()
        conn.close()

        if row:
            return TelemetryProfile(
                tool_name=row[0],
                task_hash=row[1],
                avg_energy_joules=row[2],
                avg_power_watts=row[3],
                avg_latency_seconds=row[4],
                avg_cost_usd=row[5],
                avg_tokens=row[6],
                stddev_energy=row[7],
                stddev_latency=row[8],
                num_samples=row[9],
                num_forward_passes=row[10] if row[10] else 1,
                metadata=json.loads(row[11]) if row[11] else {},
            )

        return None

    def get_coverage(self) -> Dict[str, int]:
        """Get cache coverage statistics.

        Returns:
            Dictionary mapping tool names to number of cached profiles
        """
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT tool_name, COUNT(*) as count
            FROM telemetry_profiles
            GROUP BY tool_name
            ORDER BY count DESC
            """
        )

        coverage = {row[0]: row[1] for row in cursor.fetchall()}
        conn.close()

        return coverage

    def get_all_tools(self) -> List[str]:
        """Get list of all tools in cache."""
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        cursor.execute("SELECT DISTINCT tool_name FROM telemetry_profiles")
        tools = [row[0] for row in cursor.fetchall()]

        conn.close()
        return tools

    def clear(self):
        """Clear all cached profiles."""
        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM telemetry_profiles")
        conn.commit()
        conn.close()

    def export_statistics(self) -> Dict:
        """Export cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        coverage = self.get_coverage()

        conn = sqlite3.connect(self.cache_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM telemetry_profiles")
        total_profiles = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT AVG(avg_energy_joules), AVG(avg_latency_seconds), AVG(avg_cost_usd)
            FROM telemetry_profiles
            """
        )
        avg_metrics = cursor.fetchone()

        conn.close()

        # Handle empty table case (AVG returns None when no rows)
        return {
            "total_profiles": total_profiles,
            "num_tools": len(coverage),
            "coverage_by_tool": coverage,
            "avg_energy_joules": avg_metrics[0] if avg_metrics[0] is not None else 0.0,
            "avg_latency_seconds": avg_metrics[1] if avg_metrics[1] is not None else 0.0,
            "avg_cost_usd": avg_metrics[2] if avg_metrics[2] is not None else 0.0,
        }


def hash_task(task: str) -> str:
    """Hash a task string for cache lookup.

    Args:
        task: Task/prompt string

    Returns:
        SHA256 hash (first 16 characters)
    """
    return hashlib.sha256(task.encode()).hexdigest()[:16]


# Example usage
if __name__ == "__main__":
    # Create cache
    cache = TelemetryCache("data/test_cache.db")

    # Save some profiles
    for i in range(5):
        profile = TelemetryProfile(
            tool_name="ollama:llama3.2:1b",
            task_hash=hash_task(f"test task {i}"),
            avg_energy_joules=10.0 + i,
            avg_power_watts=100.0,
            avg_latency_seconds=0.5 + i * 0.1,
            avg_cost_usd=0.0,
            avg_tokens=50,
            stddev_energy=1.0,
            stddev_latency=0.05,
        )
        cache.save_profile(profile)

    # Check coverage
    print("Cache coverage:")
    print(cache.get_coverage())

    # Export statistics
    print("\nCache statistics:")
    print(cache.export_statistics())
