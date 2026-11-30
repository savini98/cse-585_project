"""Prompt assembly. Order, most stable first:

  system:    the role's fixed instructions (identical for every county), then the county's summary
  history:   past (user, assistant) turns, oldest first
  current:   this week's user turn (the same text the stateless agents send)

With no summary and no turns this gives exactly [system, user], the original stateless request.
Rendering is a pure function of its inputs, so an unchanged history renders to identical bytes and
the server can reuse its cached prefix.

Options (opt-in, for experiments):
  layout "inline"     the layout without re-ordering: one user message with this week's state first and
                      the history after it, as text. Nothing is a stable prefix across cycles.
  bulletin, position  a state bulletin shared by all counties in a cycle: "first" puts it in the system
                      message (shared across counties, but it changes every cycle, so the history after
                      it is recomputed), "last" puts it in front of this week's turn (history stays cached,
                      but every county computes the bulletin).
"""

SUMMARY_SEP = "\n\n"
LAYOUTS = ("turns", "inline")


def render(system, summary, turns, current_user, layout="turns", bulletin=None, bulletin_pos="last"):
    sys_text = system
    if bulletin and bulletin_pos == "first":
        sys_text += SUMMARY_SEP + bulletin
    if summary:
        sys_text += SUMMARY_SEP + summary
    if bulletin and bulletin_pos != "first":
        current_user = bulletin + SUMMARY_SEP + current_user
    msgs = [{"role": "system", "content": sys_text}]
    if layout == "inline":
        text = current_user
        if turns:
            text += SUMMARY_SEP + "Earlier weeks (oldest first):\n" + "\n".join(
                f"- {t.user}\n  Reply: {t.assistant}" for t in turns)
        msgs.append({"role": "user", "content": text})
        return msgs
    for t in turns:
        msgs.append({"role": "user", "content": t.user})
        msgs.append({"role": "assistant", "content": t.assistant})
    msgs.append({"role": "user", "content": current_user})
    return msgs


def fit(messages, counter, limit):
    """Drop the oldest (user, assistant) pairs until the estimated prompt fits in `limit` tokens.
    Returns (messages, n_pairs_dropped, estimated tokens). This is the overflow safety net; a bounded
    policy should never need it."""
    msgs = list(messages)
    dropped = 0
    est = counter.count_messages(msgs)
    while est > limit and len(msgs) > 2 and msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant":
        del msgs[1:3]
        dropped += 1
        est = counter.count_messages(msgs)
    return msgs, dropped, est
