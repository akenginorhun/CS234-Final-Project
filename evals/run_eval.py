#!/usr/bin/env python3
"""CLI for running evaluation benchmarks.

Usage:
    python evals/run_eval.py --benchmark hle --limit 200 --seed 42 --model checkpoints/model
    python evals/run_eval.py --benchmark gaia --limit 200 --seed 42 --model checkpoints/model
    python evals/run_eval.py --benchmark simpleqa --limit 200 --seed 42 --model checkpoints/model
    python evals/run_eval.py --benchmark deepresearch --limit 50 --seed 42 --model checkpoints/model
"""

import argparse
from collections import Counter
import json
import os
import sys
from pathlib import Path
from typing import Optional


def str2bool(v):
    """Parse boolean from string for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
# Add src/ to path so "agents.mcp.*" imports work for orchestrator tools
sys.path.insert(1, str(Path(__file__).parent.parent.parent))

from evals.benchmarks.hle import HLERunner
from evals.benchmarks.gaia import GAIARunner
from evals.benchmarks.simpleqa import SimpleQARunner
from evals.benchmarks.deepresearch import DeepResearchRunner


def _load_jsonl_rows(jsonl_path: Path) -> list[dict]:
    """Load JSONL rows from a result file."""
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _save_tool_usage_summary(benchmark: str, output_dir: Path) -> None:
    """Aggregate tool-usage metadata from benchmark results and save it."""
    results_file_by_benchmark = {
        "hle": "hle_results.jsonl",
        "gaia": "gaia_results.jsonl",
        "simpleqa": "simpleqa_results.jsonl",
        "deepresearch": "deepresearch_results.jsonl",
    }
    results_filename = results_file_by_benchmark.get(benchmark)
    if not results_filename:
        return

    results_path = output_dir / results_filename
    if not results_path.exists():
        print(f"Warning: Results file not found, skipping tool usage summary: {results_path}")
        return

    rows = _load_jsonl_rows(results_path)

    tool_call_counter = Counter()
    tool_success_rows_counter = Counter()
    tool_failed_rows_counter = Counter()
    successful_tool_names = set()
    failed_tool_names = set()

    total_successful_calls = 0
    total_failed_calls = 0
    rows_with_tools = 0
    successful_rows = 0
    failed_rows = 0

    for row in rows:
        tools_used = row.get("tools_used") or []
        if tools_used:
            rows_with_tools += 1
            tool_call_counter.update(tools_used)

        total_successful_calls += int(row.get("tools_successful", 0) or 0)
        total_failed_calls += int(row.get("tools_failed", 0) or 0)

        if row.get("correct") is True:
            successful_rows += 1
            if tools_used:
                successful_tool_names.update(tools_used)
                tool_success_rows_counter.update(set(tools_used))
        elif row.get("correct") is False:
            failed_rows += 1
            if tools_used:
                failed_tool_names.update(tools_used)
                tool_failed_rows_counter.update(set(tools_used))

    total_tool_calls = sum(tool_call_counter.values())
    most_used_tools = []
    for tool_name, count in tool_call_counter.most_common():
        percentage = (100.0 * count / total_tool_calls) if total_tool_calls > 0 else 0.0
        most_used_tools.append({
            "tool": tool_name,
            "count": count,
            "percentage_of_tool_calls": round(percentage, 2),
        })

    summary = {
        "benchmark": benchmark,
        "results_file": str(results_path.name),
        "total_rows": len(rows),
        "rows_with_tools": rows_with_tools,
        "successful_rows": successful_rows,
        "failed_rows": failed_rows,
        "total_tool_calls": total_tool_calls,
        "total_successful_tool_calls": total_successful_calls,
        "total_failed_tool_calls": total_failed_calls,
        "successful_tools": {
            "count": len(successful_tool_names),
            "names": sorted(successful_tool_names),
            "usage_on_successful_rows": [
                {"tool": tool, "count": count}
                for tool, count in tool_success_rows_counter.most_common()
            ],
        },
        "failed_tools": {
            "count": len(failed_tool_names),
            "names": sorted(failed_tool_names),
            "usage_on_failed_rows": [
                {"tool": tool, "count": count}
                for tool, count in tool_failed_rows_counter.most_common()
            ],
        },
        "most_used_tools": most_used_tools,
    }

    summary_path = output_dir / "tool_usage_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Tool usage summary saved to {summary_path}")


def verify_api_keys(verbose: bool = True) -> bool:
    """Verify that required API keys are set and working.
    
    Checks: OpenAI, OpenRouter, Anthropic, Gemini, Tavily
    Returns True if all keys are valid, False otherwise.
    
    Legend:
      ✅ Working - key is set and verified working
      ⚠️  Set but error - key is set but API call failed
      ❌ NOT SET - key is missing
    """
    keys = {
        "OPENAI_API_KEY": None,
        "OPENROUTER_API_KEY": None,
        "ANTHROPIC_API_KEY": None,
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
        "TAVILY_API_KEY": None,
    }
    
    # Check which keys are set
    for key in keys:
        if keys[key] is None:
            keys[key] = os.environ.get(key)
    
    if verbose:
        print("\n" + "=" * 50)
        print("API Key Verification")
        print("=" * 50)
    
    all_valid = True
    results = {}
    
    # 1. OpenAI
    key = keys["OPENAI_API_KEY"]
    if not key:
        results["OpenAI"] = ("❌ NOT SET", False)
        all_valid = False
    else:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key)
            client.models.list()  # Quick API call
            results["OpenAI"] = ("✅ Working", True)
        except Exception as e:
            results["OpenAI"] = (f"⚠️  Set but error: {str(e)[:35]}", False)
            all_valid = False
    
    # 2. OpenRouter
    key = keys["OPENROUTER_API_KEY"]
    if not key:
        results["OpenRouter"] = ("❌ NOT SET", False)
        all_valid = False
    else:
        try:
            import httpx
            resp = httpx.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {key}"},
                timeout=10
            )
            if resp.status_code == 200:
                results["OpenRouter"] = ("✅ Working", True)
            else:
                results["OpenRouter"] = (f"⚠️  Set but error: HTTP {resp.status_code}", False)
                all_valid = False
        except Exception as e:
            results["OpenRouter"] = (f"⚠️  Set but error: {str(e)[:35]}", False)
            all_valid = False
    
    # 3. Anthropic (make actual API call with cheapest model)
    key = keys["ANTHROPIC_API_KEY"]
    if not key:
        results["Anthropic"] = ("❌ NOT SET", False)
        all_valid = False
    else:
        try:
            from anthropic import Anthropic
            client = Anthropic(api_key=key)
            # Minimal API call to verify key works (costs ~$0.00001)
            client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}]
            )
            results["Anthropic"] = ("✅ Working", True)
        except Exception as e:
            results["Anthropic"] = (f"⚠️  Set but error: {str(e)[:35]}", False)
            all_valid = False
    
    # 4. Gemini
    key = keys["GEMINI_API_KEY"]
    if not key:
        results["Gemini"] = ("❌ NOT SET (GEMINI_API_KEY or GOOGLE_API_KEY)", False)
        all_valid = False
    else:
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            genai.list_models()  # Quick API call
            results["Gemini"] = ("✅ Working", True)
        except Exception as e:
            results["Gemini"] = (f"⚠️  Set but error: {str(e)[:35]}", False)
            all_valid = False
    
    # 5. Tavily
    key = keys["TAVILY_API_KEY"]
    if not key:
        results["Tavily"] = ("❌ NOT SET", False)
        all_valid = False
    else:
        try:
            import httpx
            resp = httpx.post(
                "https://api.tavily.com/search",
                json={"api_key": key, "query": "test", "max_results": 1},
                timeout=10
            )
            if resp.status_code == 200:
                results["Tavily"] = ("✅ Working", True)
            else:
                results["Tavily"] = (f"⚠️  Set but error: HTTP {resp.status_code}", False)
                all_valid = False
        except Exception as e:
            results["Tavily"] = (f"⚠️  Set but error: {str(e)[:35]}", False)
            all_valid = False
    
    # Print results
    if verbose:
        for name, (status, _) in results.items():
            print(f"  {name:12} {status}")
        print("=" * 50)
        
        # Count issues
        missing = sum(1 for s, _ in results.values() if "NOT SET" in s)
        errors = sum(1 for s, _ in results.values() if "Set but error" in s)
        
        if all_valid:
            print("✅ All API keys verified!")
        elif missing > 0 and errors > 0:
            print(f"❌ {missing} key(s) missing, ⚠️  {errors} key(s) not working")
        elif missing > 0:
            print(f"❌ {missing} API key(s) missing")
        else:
            print(f"⚠️  {errors} API key(s) set but not working")
        print()
    
    return all_valid


def verify_tools(verbose: bool = True) -> bool:
    """Verify that all orchestrator tools are functional by running each with a minimal test input.

    Uses the same initialization path as the actual evaluation.

    Legend:
      ✅ Working       - tool loaded and executed successfully
      ⚠️  Error        - tool loaded but execution failed
      ❌ Failed to load - tool could not be imported/initialized
    """
    from evals.orchestrator_eval import OrchestratorEvaluator
    from prompt_registry import AVAILABLE_TOOLS

    # Minimal inputs: free/local tools get deterministic inputs; LLM tools get a
    # one-word prompt to keep token cost as low as possible.
    DUMMY_INPUTS = {
        "calculator": "1 + 1",
        "think": "sanity check",
        "code_interpreter": "print(1 + 1)",
        "web_search": "test",
    }
    LLM_INPUT = "Say 'ok'."

    if verbose:
        print("\n" + "=" * 50)
        print("Tool Verification")
        print("=" * 50)

    # Initialise tools through the same code path used during evaluation.
    evaluator = OrchestratorEvaluator(
        model_fn=lambda s, m: "FINAL_ANSWER: test",
        max_turns=1,
        verbose=False,
    )

    all_valid = True
    results = {}

    for tool_name in AVAILABLE_TOOLS:
        if tool_name not in evaluator.tools:
            reason = evaluator.tool_errors.get(tool_name, "unknown error")
            results[tool_name] = (f"❌ Failed to load: {reason}", False)
            all_valid = False
            continue

        dummy = DUMMY_INPUTS.get(tool_name, LLM_INPUT)
        try:
            result = evaluator.tools[tool_name].execute(dummy)
            if result.content:
                results[tool_name] = ("✅ Working", True)
            else:
                results[tool_name] = ("⚠️  Empty response", False)
                all_valid = False
        except Exception as e:
            results[tool_name] = (f"⚠️  Error: {str(e)[:50]}", False)
            all_valid = False

    if verbose:
        for name, (status, _) in results.items():
            print(f"  {name:50} {status}")
        print("=" * 50)

        failing = sum(1 for _, ok in results.values() if not ok)
        if all_valid:
            print("✅ All tools verified!")
        else:
            print(f"❌ {failing} tool(s) failed")
        print()

    return all_valid


def create_descriptive_output_dir(
    base_dir: str,
    model_name: str,
    benchmark: str,
    limit: Optional[int] = None,
    seed: int = 42,
    split: Optional[str] = None,
    domain: Optional[str] = None,
    orchestrator: bool = True,
) -> Path:
    """Create a descriptive output directory name.
    
    Format: {benchmark}-{model}-n{limit}-s{seed}-{split}-{domain}-{orch_flag}
    """
    import re
    
    # Sanitize model name (remove path separators, special chars)
    model_safe = re.sub(r'[^\w\-.]', '_', model_name.replace('/', '_').replace('\\', '_'))
    # Truncate if too long
    if len(model_safe) > 50:
        model_safe = model_safe[:50]
    
    # Build directory name parts
    parts = [benchmark, model_safe]
    
    if limit:
        parts.append(f"n{limit}")
    
    parts.append(f"s{seed}")
    
    if split and split != "test":
        parts.append(f"split{split}")
    
    if domain:
        # For benchmarks with default domains, only include if not default
        default_domains = {
            "gaia": "all",
            "simpleqa": "all",
            "deepresearch": "all",
        }
        if domain != default_domains.get(benchmark, None):
            parts.append(f"d{domain}")
    
    # Add orchestrator flag
    parts.append("orch" if orchestrator else "no-orch")
    
    dir_name = "-".join(parts)
    output_path = Path(base_dir) / dir_name
    return output_path


def _resolve_hf_repo(model_name: str):
    """Inspect an HF repo for checkpoint-structured training outputs.

    Returns ``(subfolder, is_lora, is_fsdp)`` where *subfolder* points to the
    latest ``checkpoint-N`` directory (or ``None`` when the repo has loadable
    files at root).  *is_fsdp* is True when the checkpoint uses FSDP
    distributed-checkpoint shards (.distcp files).
    """
    import re
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        all_files = api.list_repo_files(model_name)
    except Exception:
        return None, False, False

    root_files = {f for f in all_files if "/" not in f}

    if "adapter_config.json" in root_files:
        return None, True, False
    if "config.json" in root_files:
        return None, False, False

    ckpt_numbers = set()
    for f in all_files:
        m = re.match(r"^checkpoint-(\d+)/", f)
        if m:
            ckpt_numbers.add(int(m.group(1)))

    if not ckpt_numbers:
        return None, False, False

    latest = max(ckpt_numbers)
    subfolder = f"checkpoint-{latest}"
    print(f"Found {len(ckpt_numbers)} checkpoint(s), using latest: {subfolder}")

    prefix = f"{subfolder}/"
    ckpt_contents = {f[len(prefix):] for f in all_files if f.startswith(prefix)}
    is_lora = any(c == "adapter_config.json" for c in ckpt_contents if "/" not in c)
    is_fsdp = any(c.endswith(".distcp") for c in ckpt_contents)
    return subfolder, is_lora, is_fsdp


def _resolve_local_checkpoint_dir(model_path: Path):
    """Inspect a local model directory for checkpoint-structured outputs.

    Returns ``(subfolder, is_lora, is_fsdp)`` where *subfolder* points to the
    latest ``checkpoint-N`` directory (or ``None`` when root is directly
    loadable).
    """
    import re

    try:
        root_files = {p.name for p in model_path.iterdir() if p.is_file()}
    except Exception:
        return None, False, False

    if "adapter_config.json" in root_files:
        return None, True, False
    if "config.json" in root_files:
        return None, False, False

    ckpt_numbers = []
    for p in model_path.iterdir():
        if not p.is_dir():
            continue
        m = re.match(r"^checkpoint-(\d+)$", p.name)
        if m:
            ckpt_numbers.append(int(m.group(1)))

    if not ckpt_numbers:
        return None, False, False

    latest = max(ckpt_numbers)
    subfolder = f"checkpoint-{latest}"
    print(f"Found {len(ckpt_numbers)} local checkpoint(s), using latest: {subfolder}")
    ckpt_dir = model_path / subfolder
    is_lora = (ckpt_dir / "adapter_config.json").exists()
    is_fsdp = any(ckpt_dir.rglob("*.distcp"))
    return subfolder, is_lora, is_fsdp


def _ensure_pathlib_local_unpickle_compat():
    """Provide Py<3.13 compatibility for pickles referencing pathlib._local."""
    import pathlib
    import sys
    import types

    if "pathlib._local" in sys.modules:
        return

    compat_mod = types.ModuleType("pathlib._local")
    for name in ("Path", "PurePath", "PosixPath", "PurePosixPath", "WindowsPath", "PureWindowsPath"):
        if hasattr(pathlib, name):
            setattr(compat_mod, name, getattr(pathlib, name))
    sys.modules["pathlib._local"] = compat_mod


def _load_fsdp_checkpoint_from_hf(model_name, subfolder, torch_dtype=None):
    """Download, consolidate, and load an FSDP LoRA checkpoint from HF.

    Converts distributed-checkpoint shards into a standard PEFT adapter
    directory and loads via PeftModel.from_pretrained.
    """
    import os
    import tempfile
    import torch
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    from huggingface_hub import snapshot_download, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import save_file

    _ensure_pathlib_local_unpickle_compat()

    if torch_dtype is None:
        torch_dtype = torch.bfloat16

    cfg_path = hf_hub_download(model_name, "training_config.json")
    with open(cfg_path) as f:
        training_config = json.load(f)
    base_model_name = training_config["base_model"]
    lora_rank = training_config.get("lora_rank", 64)
    lora_alpha = training_config.get("lora_alpha", 128)

    print(f"Downloading FSDP checkpoint: {model_name}/{subfolder} ...")
    local_dir = snapshot_download(
        model_name,
        allow_patterns=[f"{subfolder}/pytorch_model_fsdp_0/*"],
    )
    dcp_path = os.path.join(local_dir, subfolder, "pytorch_model_fsdp_0")

    print("Consolidating FSDP checkpoint ...")
    consolidated_path = os.path.join(local_dir, subfolder, "_consolidated.pt")
    dcp_to_torch_save(dcp_path, consolidated_path)
    state_dict = torch.load(consolidated_path, map_location="cpu", weights_only=True)
    os.unlink(consolidated_path)
    if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]
    print(f"Consolidated state dict: {len(state_dict)} keys")

    lora_keys = [k for k in state_dict if "lora_" in k]
    if not lora_keys:
        raise ValueError(
            f"No LoRA weights found in FSDP checkpoint. "
            f"Sample keys: {list(state_dict.keys())[:5]}"
        )

    target_modules = set()
    adapter_state = {}
    for key in lora_keys:
        parts = key.split(".")
        for i, part in enumerate(parts):
            if part in ("lora_A", "lora_B"):
                target_modules.add(parts[i - 1])
                break

        new_key = key
        for tag in ("lora_A", "lora_B"):
            marker = f".{tag}."
            if marker in new_key:
                head, tail = new_key.split(marker, 1)
                tail = tail.split(".")[-1]  # drop adapter name like "default"
                new_key = f"{head}.{tag}.{tail}"
                break
        if not new_key.startswith("base_model.model."):
            new_key = f"base_model.model.{new_key}"
        adapter_state[new_key] = state_dict[key]

    del state_dict
    print(f"Detected LoRA target modules: {sorted(target_modules)}")

    with tempfile.TemporaryDirectory() as tmpdir:
        save_file(adapter_state, os.path.join(tmpdir, "adapter_model.safetensors"))
        del adapter_state

        adapter_cfg = {
            "auto_mapping": None,
            "base_model_name_or_path": base_model_name,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.0,
            "modules_to_save": None,
            "peft_type": "LORA",
            "r": lora_rank,
            "target_modules": sorted(target_modules),
            "task_type": "CAUSAL_LM",
        }
        with open(os.path.join(tmpdir, "adapter_config.json"), "w") as f:
            json.dump(adapter_cfg, f, indent=2)

        print(f"Loading base model: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        print("Loading LoRA adapter from consolidated checkpoint ...")
        model = PeftModel.from_pretrained(base_model, tmpdir)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    print("FSDP LoRA checkpoint loaded successfully")
    return model, tokenizer


def _load_fsdp_checkpoint_from_local(model_path: Path, subfolder, torch_dtype=None):
    """Consolidate and load an FSDP LoRA checkpoint from local disk."""
    import os
    import tempfile
    import torch
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import save_file

    _ensure_pathlib_local_unpickle_compat()

    if torch_dtype is None:
        torch_dtype = torch.bfloat16

    cfg_path = model_path / "training_config.json"
    with open(cfg_path) as f:
        training_config = json.load(f)
    base_model_name = training_config["base_model"]
    lora_rank = training_config.get("lora_rank", 64)
    lora_alpha = training_config.get("lora_alpha", 128)

    dcp_path = model_path / subfolder / "pytorch_model_fsdp_0"
    print(f"Consolidating local FSDP checkpoint: {dcp_path}")
    with tempfile.TemporaryDirectory() as tmpdir:
        consolidated_path = os.path.join(tmpdir, "_consolidated.pt")
        dcp_to_torch_save(str(dcp_path), consolidated_path)
        state_dict = torch.load(consolidated_path, map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]

    print(f"Consolidated state dict: {len(state_dict)} keys")

    lora_keys = [k for k in state_dict if "lora_" in k]
    if not lora_keys:
        raise ValueError(
            f"No LoRA weights found in local FSDP checkpoint. "
            f"Sample keys: {list(state_dict.keys())[:5]}"
        )

    target_modules = set()
    adapter_state = {}
    for key in lora_keys:
        parts = key.split(".")
        for i, part in enumerate(parts):
            if part in ("lora_A", "lora_B"):
                target_modules.add(parts[i - 1])
                break

        new_key = key
        for tag in ("lora_A", "lora_B"):
            marker = f".{tag}."
            if marker in new_key:
                head, tail = new_key.split(marker, 1)
                tail = tail.split(".")[-1]  # drop adapter name like "default"
                new_key = f"{head}.{tag}.{tail}"
                break
        if not new_key.startswith("base_model.model."):
            new_key = f"base_model.model.{new_key}"
        adapter_state[new_key] = state_dict[key]

    del state_dict
    print(f"Detected LoRA target modules: {sorted(target_modules)}")

    with tempfile.TemporaryDirectory() as tmpdir:
        save_file(adapter_state, os.path.join(tmpdir, "adapter_model.safetensors"))
        del adapter_state

        adapter_cfg = {
            "auto_mapping": None,
            "base_model_name_or_path": base_model_name,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.0,
            "modules_to_save": None,
            "peft_type": "LORA",
            "r": lora_rank,
            "target_modules": sorted(target_modules),
            "task_type": "CAUSAL_LM",
        }
        with open(os.path.join(tmpdir, "adapter_config.json"), "w") as f:
            json.dump(adapter_cfg, f, indent=2)

        print(f"Loading base model: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        print("Loading LoRA adapter from consolidated checkpoint ...")
        model = PeftModel.from_pretrained(base_model, tmpdir)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    print("FSDP LoRA checkpoint loaded successfully")
    return model, tokenizer


def create_model_fn(model_name: str, temperature: float = 0.7, max_tokens: int = 8192, repetition_penalty: float = 1.1, enable_thinking: bool = False):
    """Create model inference function based on model name.

    Supports:
    - openrouter:<model> - Use OpenRouter API
    - openai:<model> - Use OpenAI API
    - anthropic:<model> - Use Anthropic API
    - vllm:<model>@<port> - Use vLLM server
    - Local path - Load with transformers
    """
    if model_name.startswith("openrouter:"):
        from agents.mcp.openrouter_server import OpenRouterMCPServer
        model = model_name.split(":", 1)[1]
        server = OpenRouterMCPServer(model_name=model, temperature=temperature)

        def model_fn(system_prompt, messages):
            # Format messages for OpenRouter
            formatted_messages = []
            if system_prompt:
                formatted_messages.append({"role": "system", "content": system_prompt})
            for msg in messages:
                formatted_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
            # Use server's execute method with formatted prompt
            full_prompt = (system_prompt + "\n\n") if system_prompt else ""
            for msg in messages:
                role = "User" if msg["role"] == "user" else "Assistant"
                full_prompt += f"{role}: {msg['content']}\n"
            full_prompt += "Assistant:"
            result = server.execute(full_prompt)
            return result.content

        return model_fn

    elif model_name.startswith("openai:"):
        import os
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        model = model_name.split(":", 1)[1]

        def model_fn(system_prompt, messages):
            formatted_messages = []
            if system_prompt:
                formatted_messages.append({"role": "system", "content": system_prompt})
            for msg in messages:
                formatted_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
            response = client.chat.completions.create(
                model=model,
                messages=formatted_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content

        return model_fn

    elif model_name.startswith("anthropic:"):
        import os
        from anthropic import Anthropic
        client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        model = model_name.split(":", 1)[1]

        def model_fn(system_prompt, messages):
            formatted_messages = []
            for msg in messages:
                formatted_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
            kwargs = dict(
                model=model,
                messages=formatted_messages,
                max_tokens=4096,
            )
            if system_prompt:
                kwargs["system"] = system_prompt
            response = client.messages.create(**kwargs)
            return response.content[0].text

        return model_fn

    elif model_name.startswith("vllm:"):
        from agents.mcp.vllm_server import VLLMMCPServer
        model_spec = model_name.split(":", 1)[1]
        if "@" in model_spec:
            model, port = model_spec.rsplit("@", 1)
            vllm_url = f"http://localhost:{port}"
        else:
            model = model_spec
            vllm_url = "http://localhost:8000"

        server = VLLMMCPServer(model_name=model, vllm_url=vllm_url)

        def model_fn(system_prompt, messages):
            full_prompt = (system_prompt + "\n\n") if system_prompt else ""
            for msg in messages:
                role = "User" if msg["role"] == "user" else "Assistant"
                full_prompt += f"{role}: {msg['content']}\n"
            full_prompt += "Assistant:"
            result = server.execute(full_prompt)
            return result.content

        return model_fn

    else:
        # Assume it's a HuggingFace model path - load with transformers
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            print(f"Loading model: {model_name}")
            
            # Check if this is a local path
            model_path = Path(model_name)
            is_local = model_path.exists()
            
            # Check if this is a LoRA adapter (has adapter_config.json)
            is_lora = is_local and (model_path / "adapter_config.json").exists()
            
            if is_lora:
                print("Detected LoRA adapter, loading base model first...")
                from peft import PeftModel
                
                # Read adapter config to get base model name
                with open(model_path / "adapter_config.json") as f:
                    adapter_config = json.load(f)
                base_model_name = adapter_config.get("base_model_name_or_path", "Qwen/Qwen3-4B")
                print(f"Base model: {base_model_name}")
                
                # Load base model
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                
                # Load LoRA adapter (use absolute path)
                model = PeftModel.from_pretrained(base_model, str(model_path.absolute()))
                print("LoRA adapter loaded successfully")
                
                # Load tokenizer from base model
                tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
            elif is_local:
                subfolder, is_local_lora, is_local_fsdp = _resolve_local_checkpoint_dir(model_path)
                if is_local_fsdp:
                    model, tokenizer = _load_fsdp_checkpoint_from_local(
                        model_path, subfolder, torch_dtype=torch.bfloat16,
                    )
                elif is_local_lora:
                    from peft import PeftModel

                    adapter_dir = model_path / subfolder if subfolder else model_path
                    with open(adapter_dir / "adapter_config.json") as f:
                        adapter_config = json.load(f)
                    base_model_name = adapter_config.get("base_model_name_or_path")
                    print(f"Local LoRA adapter, base model: {base_model_name}")

                    tokenizer = AutoTokenizer.from_pretrained(
                        base_model_name, trust_remote_code=True,
                    )
                    base_model = AutoModelForCausalLM.from_pretrained(
                        base_model_name,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    model = PeftModel.from_pretrained(base_model, str(adapter_dir.absolute()))
                    print("LoRA adapter loaded successfully from local checkpoint")
                else:
                    # Local full model
                    print(f"Loading local model from: {model_path.absolute()}")
                    tokenizer = AutoTokenizer.from_pretrained(str(model_path.absolute()), trust_remote_code=True)
                    model = AutoModelForCausalLM.from_pretrained(
                        str(model_path.absolute()),
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
            else:
                # HuggingFace Hub model – may be a standard repo or a
                # training-output repo with checkpoint-N subdirectories.
                print(f"Loading from HuggingFace Hub: {model_name}")
                subfolder, is_hf_lora, is_fsdp = _resolve_hf_repo(model_name)

                if is_fsdp:
                    model, tokenizer = _load_fsdp_checkpoint_from_hf(
                        model_name, subfolder, torch_dtype=torch.bfloat16,
                    )
                elif is_hf_lora:
                    from peft import PeftModel
                    from huggingface_hub import hf_hub_download

                    cfg_path = hf_hub_download(
                        model_name, "adapter_config.json",
                        subfolder=subfolder,
                    )
                    with open(cfg_path) as f:
                        adapter_config = json.load(f)
                    base_model_name = adapter_config.get("base_model_name_or_path")
                    print(f"LoRA adapter on HF Hub, base model: {base_model_name}")

                    tokenizer = AutoTokenizer.from_pretrained(
                        base_model_name, trust_remote_code=True,
                    )
                    base_model = AutoModelForCausalLM.from_pretrained(
                        base_model_name,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    peft_kwargs = {}
                    if subfolder:
                        peft_kwargs["subfolder"] = subfolder
                    model = PeftModel.from_pretrained(base_model, model_name, **peft_kwargs)
                    print("LoRA adapter loaded successfully from HF Hub")
                else:
                    model_kwargs = {"subfolder": subfolder} if subfolder else {}
                    try:
                        tokenizer = AutoTokenizer.from_pretrained(
                            model_name, trust_remote_code=True,
                        )
                    except Exception:
                        tokenizer = AutoTokenizer.from_pretrained(
                            model_name, trust_remote_code=True, **model_kwargs,
                        )
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                        trust_remote_code=True,
                        **model_kwargs,
                    )

            def model_fn(system_prompt, messages):
                # Format for chat
                chat_messages = []
                if system_prompt:
                    chat_messages.append({"role": "system", "content": system_prompt})
                for msg in messages:
                    chat_messages.append({
                        "role": msg["role"],
                        "content": msg["content"],
                    })

                # Apply chat template
                template_kwargs = dict(
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if enable_thinking is not None:
                    template_kwargs["enable_thinking"] = enable_thinking
                text = tokenizer.apply_chat_template(
                    chat_messages,
                    **template_kwargs,
                )

                # Generate (match training: max_tokens, temperature, repetition_penalty)
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                gen_kwargs = dict(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    top_p=0.9 if temperature > 0 else None,
                )
                if temperature > 0 and repetition_penalty != 1.0:
                    gen_kwargs["repetition_penalty"] = repetition_penalty
                outputs = model.generate(**gen_kwargs)
                response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                return response

            return model_fn

        except Exception as e:
            raise ValueError(f"Could not load model {model_name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation benchmarks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Benchmark selection
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        choices=["gaia", "hle", "simpleqa", "deepresearch"],
        help="Benchmark to run",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Benchmark domain (simpleqa: topic, gaia: level)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate",
    )

    # Model
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model to evaluate (e.g., openrouter:qwen/qwen3-8b, Qwen/Qwen3-8B)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for generation",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Max tokens for generation",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Repetition penalty (1.0 = off; match training)",
    )

    # Evaluation settings
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum conversation turns",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of samples to evaluate in parallel (default: 8). "
             "Set to 1 for sequential execution or when using local GPU models.",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evals/results",
        help="Directory to save results (only used when --model is not a local path; else results go under <model>/evals/)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose output with full orchestrator traces",
    )

    # Periodic save
    parser.add_argument(
        "--save-interval",
        type=int,
        default=10,
        help="Save intermediate results every N minutes (default: 10)",
    )

    # Orchestrator mode - matches training setup exactly
    parser.add_argument(
        "--orchestrator",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable orchestrator mode with full tool execution (matches training)",
    )

    # Thinking mode (for Qwen3 and similar models)
    parser.add_argument(
        "--enable-thinking",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable thinking mode (<think> blocks) for models that support it (e.g. Qwen3). "
             "Off by default — the Think tool provides explicit reasoning when needed. "
             "Usage: --enable-thinking, --enable-thinking true, --enable-thinking false",
    )

    args = parser.parse_args()

    # Load environment
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        print(f"Loading environment from {env_path}")
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.replace("export ", "").strip()
                    value = value.strip().strip('"').strip("'")
                    os.environ[key] = value

    verbose = args.verbose  # False=default summary, True=full traces

    # Verify API keys and tools before running evaluation
    if args.orchestrator:
        if not verify_api_keys(verbose=True):
            print("❌ Some API keys are missing or invalid. Cannot run evaluation.")
            print("   Please set all required API keys and try again.")
            sys.exit(1)

        if not verify_tools(verbose=True):
            print("❌ Some tools failed to load or execute. Cannot run evaluation.")
            print("   Please check the errors above and fix the failing tools.")
            sys.exit(1)

    # Eval results go under the model checkpoint folder when model is a local path
    model_path = Path(args.model)
    if model_path.exists():
        base_dir = str((model_path.resolve() / "evals"))
    else:
        base_dir = args.output_dir

    # Create descriptive output directory (before model load so we always have a run record)
    descriptive_output_dir = create_descriptive_output_dir(
        base_dir=base_dir,
        model_name=args.model,
        benchmark=args.benchmark,
        limit=args.limit,
        seed=args.seed,
        split=args.split,
        domain=args.domain,
        orchestrator=args.orchestrator,
    )
    descriptive_output_dir = descriptive_output_dir.resolve()
    descriptive_output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "benchmark": args.benchmark,
        "domain": args.domain,
        "split": args.split,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "repetition_penalty": args.repetition_penalty,
        "limit": args.limit,
        "seed": args.seed,
        "max_turns": args.max_turns,
        "orchestrator": args.orchestrator,
        "enable_thinking": args.enable_thinking,
        "concurrency": args.concurrency,
    }
    with open(descriptive_output_dir / "run_config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    print("=" * 60)
    print("Evaluation Configuration")
    print("=" * 60)
    print(f"Benchmark: {args.benchmark}")
    print(f"Domain: {args.domain or '(benchmark default)'}")
    print(f"Model: {args.model}")
    print(f"Temperature: {args.temperature}")
    print(f"Limit: {args.limit or 'None (all samples)'}")
    print(f"Orchestrator Mode: {args.orchestrator}")
    print(f"Thinking Mode: {args.enable_thinking}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Verbose: {verbose}")
    print(f"Results dir (absolute): {descriptive_output_dir}")
    print("=" * 60)

    # Create model function with training-matched parameters
    print(f"\nInitializing model: {args.model}")
    print(f"  Temperature: {args.temperature} (training used 0.7)")
    print(f"  Max tokens: {args.max_tokens} (training used 8192)")
    print(f"  Repetition penalty: {args.repetition_penalty}")
    print(f"  Thinking: {args.enable_thinking}")
    model_fn = create_model_fn(args.model, args.temperature, args.max_tokens, args.repetition_penalty, enable_thinking=args.enable_thinking)

    # Wrap with orchestrator if enabled (matches training setup exactly)
    if args.orchestrator:
        print("Enabling orchestrator mode with full tool execution...")
        print("  Using EXACT training prompts with all examples")
        print("  Using EXACT training tools (15+ tools including all LLMs)")
        from evals.orchestrator_eval import create_orchestrator_model_fn
        from prompt_registry import AVAILABLE_TOOLS
        model_fn = create_orchestrator_model_fn(
            model_fn=model_fn,
            max_turns=args.max_turns,
            verbose=verbose,
        )
        tool_names = list(AVAILABLE_TOOLS)
        print(f"Orchestrator mode enabled with {len(tool_names)} tools: {', '.join(tool_names[:5])}...")

    # Run benchmark
    if args.benchmark == "hle":
        runner = HLERunner(
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            verbose=verbose,
            output_dir=str(descriptive_output_dir),
            save_interval_minutes=args.save_interval,
            concurrency=args.concurrency,
        )

        metrics = runner.run(model_fn=model_fn, orchestrator=args.orchestrator)

        print("\n" + "=" * 60)
        print("Results Summary - Humanity's Last Exam")
        print("=" * 60)
        print(f"Overall Accuracy: {metrics.accuracy:.2%}")
        print(f"Multiple Choice Accuracy: {metrics.mc_accuracy:.2%}")
        print(f"Short Answer Accuracy: {metrics.short_answer_accuracy:.2%}")
        print(f"Average Latency: {metrics.avg_latency:.2f}s")
        print(f"Total Questions: {metrics.total_questions}")
        print(f"Correct Answers: {metrics.correct_answers}")
        if metrics.subject_metrics:
            print("\nPer-Subject Accuracy:")
            for subject, data in sorted(metrics.subject_metrics.items()):
                print(f"  {subject}: {data['accuracy']:.2%} ({data['total']} questions)")
        print("=" * 60)

    elif args.benchmark == "gaia":
        runner = GAIARunner(
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            domain=args.domain or "all",
            verbose=verbose,
            output_dir=str(descriptive_output_dir),
            save_interval_minutes=args.save_interval,
        )

        metrics = runner.run(model_fn=model_fn, orchestrator=args.orchestrator)

        print("\n" + "=" * 60)
        print("Results Summary - GAIA")
        print("=" * 60)
        print(f"Overall Accuracy: {metrics.accuracy:.2%}")
        print(f"Level 1 Accuracy: {metrics.level1_accuracy:.2%}")
        print(f"Level 2 Accuracy: {metrics.level2_accuracy:.2%}")
        print(f"Level 3 Accuracy: {metrics.level3_accuracy:.2%}")
        print(f"Average Latency: {metrics.avg_latency:.2f}s")
        print(f"Total Tasks: {metrics.total_tasks}")
        print(f"Correct Tasks: {metrics.correct_tasks}")
        print("=" * 60)

    elif args.benchmark == "simpleqa":
        runner = SimpleQARunner(
            split="eval",
            limit=args.limit,
            seed=args.seed,
            domain=args.domain or "all",
            verbose=verbose,
            output_dir=str(descriptive_output_dir),
            save_interval_minutes=args.save_interval,
        )

        metrics = runner.run(model_fn=model_fn, orchestrator=args.orchestrator)

        print("\n" + "=" * 60)
        print("Results Summary - SimpleQA Verified")
        print("=" * 60)
        print(f"F1 Score: {metrics.f1:.2%}")
        print(f"Accuracy: {metrics.accuracy:.2%}")
        print(f"Correct: {metrics.correct_rate:.2%} ({metrics.correct_count})")
        print(f"Incorrect: {metrics.incorrect_rate:.2%} ({metrics.incorrect_count})")
        print(f"Not Attempted: {metrics.not_attempted_rate:.2%} ({metrics.not_attempted_count})")
        print(f"Average Latency: {metrics.avg_latency:.2f}s")
        print(f"Total Questions: {metrics.total_questions}")
        if metrics.topic_metrics:
            print("\nPer-Topic F1:")
            for topic, data in sorted(metrics.topic_metrics.items()):
                print(f"  {topic}: {data['f1']:.2%} ({data['total']} questions)")
        print("=" * 60)

    elif args.benchmark == "deepresearch":
        runner = DeepResearchRunner(
            limit=args.limit,
            seed=args.seed,
            domain=args.domain or "all",
            verbose=verbose,
            output_dir=str(descriptive_output_dir),
            save_interval_minutes=args.save_interval,
        )

        metrics = runner.run(model_fn=model_fn, orchestrator=args.orchestrator)

        print("\n" + "=" * 60)
        print("Results Summary - DeepResearch-Bench (RACE)")
        print("=" * 60)
        print(f"Overall Score: {metrics.overall_score:.4f}")
        print(f"Comprehensiveness: {metrics.comprehensiveness_score:.4f}")
        print(f"Insight: {metrics.insight_score:.4f}")
        print(f"Instruction Following: {metrics.instruction_following_score:.4f}")
        print(f"Readability: {metrics.readability_score:.4f}")
        print(f"Average Latency: {metrics.avg_latency:.2f}s")
        print(f"Total Tasks: {metrics.total_tasks}")
        print(f"(Scores are 0-1 ratios: target / (target + reference))")
        if metrics.category_metrics:
            print("\nPer-Category Scores:")
            for cat, data in sorted(metrics.category_metrics.items()):
                print(f"  {cat}: {data['overall_score']:.4f} ({data['total']} tasks)")
        print("=" * 60)

    else:
        print(f"Benchmark '{args.benchmark}' not yet implemented")
        print("Available: hle, gaia, simpleqa, deepresearch")
        sys.exit(1)

    _save_tool_usage_summary(args.benchmark, descriptive_output_dir)

    print("\nEvaluation complete!")
    print(f"Results directory: {descriptive_output_dir}")

if __name__ == "__main__":
    main()
