"""Loads the runtime.kv eviction policy into every vLLM process (API server and V1 engine core, whether
started by fork or spawn). Active only when KV_POLICY is set; otherwise it does nothing.

    KV_POLICY=sched PYTHONPATH=<repo>/kvplugin python -m vllm.entrypoints.openai.api_server ...

The patch is applied right after vllm.v1.core.kv_cache_manager is first imported (runtime/kv/vllm_patch.py).
The repository root is appended (not prepended) to sys.path, so it cannot shadow vLLM's own modules.
"""
import os
import sys

_POLICY = os.environ.get("KV_POLICY")

if _POLICY:
    import importlib.abc
    import importlib.util

    _REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _TARGET = "vllm.v1.core.kv_cache_manager"

    class _KVHook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module, _run=run):
                _run(module)
                if _REPO not in sys.path:
                    sys.path.append(_REPO)
                from runtime.kv.vllm_patch import install
                install(module, _POLICY, os.environ.get("KV_STATS"))
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _KVHook())
