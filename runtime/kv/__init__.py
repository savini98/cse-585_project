"""KV-cache management for the LLM agents: schedule hints, eviction policies (for vLLM and for the
simulator), a trace-driven model of vLLM's prefix cache, and the vLLM patch. Pure Python; vLLM is
imported only by vllm_patch.install, inside the server. See CONTEXT_KV_PLAN.md §5.4–5.6."""
from .hints import IM_START, Hint, Planner, decode, keep_tokens
from .queues import LRUQueue, ScheduleQueue, make_queue

__all__ = ["Hint", "Planner", "decode", "keep_tokens", "IM_START", "LRUQueue", "ScheduleQueue", "make_queue"]
