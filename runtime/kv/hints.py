"""Schedule hints that travel with each LLM request, so the KV cache knows when a conversation comes back.

The runtime knows its own schedule: every county calls the government agent and its regional agent once
per cycle, in an order fixed by the task graph. A request therefore carries

  conv    the conversation it belongs to ("<county>/<role>")
  seq     its position in the planned call order (a global counter; larger = later)
  next    the planned position of the same conversation's next call (-1 = unknown or never)
  keep    how many leading chat messages of this prompt the next call will start with
          (-1 = all of them plus this reply; 0 = none; 1 = the system message only)

They are packed into the OpenAI request's `request_id` (vLLM keeps it as "chatcmpl-<id>"), so no server
API change is needed and a server without the KV plugin simply ignores them.
"""
import uuid
from dataclasses import dataclass

TAG = "kv|"
IM_START = 151644          # Qwen2.5 "<|im_start|>": every ChatML message (and the generation prompt) starts with it


@dataclass(frozen=True)
class Hint:
    conv: str
    seq: int
    next: int
    keep: int

    def encode(self):
        return f"{TAG}{self.conv}|{self.seq}|{self.next}|{self.keep}|{uuid.uuid4().hex[:12]}"


def decode(request_id):
    """request_id as seen by the engine ('chatcmpl-kv|...') -> Hint, or None if it carries no hint."""
    if not request_id:
        return None
    i = request_id.find(TAG)
    if i < 0:
        return None
    parts = request_id[i + len(TAG):].split("|")
    if len(parts) < 4:
        return None
    try:
        return Hint(parts[0], int(parts[1]), int(parts[2]), int(parts[3]))
    except ValueError:
        return None


def keep_tokens(prompt_ids, n_total, keep, msg_token=IM_START):
    """Number of leading tokens of a request (prompt + generated) that its conversation's next prompt
    starts with. keep < 0: everything; keep = m: up to the start of message m (0-based)."""
    if keep < 0:
        return n_total
    starts = [i for i, t in enumerate(prompt_ids) if t == msg_token]
    return starts[keep] if keep < len(starts) else len(prompt_ids)


class Planner:
    """Planned call positions for a periodic burst: cycle k serves `order` (list of conversation keys,
    each called once per cycle, roles in a fixed order). Positions are scaled by 4 so idle-time calls
    (prewarm) can be placed between bursts."""

    SCALE = 4

    def __init__(self, calls_per_cycle):
        self.n = calls_per_cycle

    def seq(self, k, pos):
        return self.SCALE * (k * self.n + pos)

    def idle_seq(self, k):
        """A position after cycle k's burst and before cycle k+1's."""
        return self.seq(k + 1, 0) - 1
