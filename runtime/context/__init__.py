"""Context layer for the LLM agents: per-county conversation threads, context policies, compaction,
prompt assembly and the KV budget. Pure Python (no torch, numpy or requests), so it runs and is tested
anywhere. See CONTEXT_KV_PLAN.md."""
from .budget import auto_marks, conversations_per_server, kv_bytes_per_token, pool_tokens_estimate
from .builder import fit, render
from .manager import ContextManager, manager_from_cfg
from .policies import POLICIES, make_policy
from .store import ContextStore, Thread, Turn
from .summarizer import TemplateSummarizer, make_summarizer
from .tokens import TokenCounter

__all__ = ["ContextManager", "manager_from_cfg", "POLICIES", "make_policy", "ContextStore", "Thread", "Turn",
           "TemplateSummarizer", "make_summarizer", "TokenCounter", "render", "fit", "auto_marks",
           "conversations_per_server", "kv_bytes_per_token", "pool_tokens_estimate"]
