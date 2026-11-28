"""History-dependent directives and their ground truth (CONTEXT_KV_PLAN.md §5.3, RQ4).

With explicit directives ("schools closed, workplaces open") every context policy gives the same decision,
so the history in the prompt never matters. Here the same target settings can be phrased so that the
regional agent needs its past weeks to resolve them:

  style         example                                                         look-back needed
  explicit      "Schools must be closed and workplaces open for the next 7 days."    0
  continue      "Keep the current school and workplace settings unchanged."          1 (also in the prompt)
  revert        "Return to the settings in place before the most recent change."    weeks since that change
  ago           "Apply the same settings as 3 weeks ago."                            N
  conditional   "Close workplaces if reported cases rose in each of the last two
                 weeks; otherwise keep them open. Schools must be open."             2 (case history)

`styled_directive` picks a style that is valid for the target (the phrasing must resolve to it) and
returns the text with its ground truth. The choice is a deterministic function of (seed, cycle, region).
"""
import hashlib
import random

STYLES = ("explicit", "continue", "revert", "ago", "conditional")
WEIGHTS = {"explicit": 0.15, "continue": 0.15, "revert": 0.2, "ago": 0.35, "conditional": 0.15}


def _word(closed):
    return "closed" if closed else "open"


def explicit_text(s, w):
    return (f"Schools must be {_word(s)} and workplaces must be {_word(w)} for the next 7 days.")


def candidates(target, history, cases, max_ago=8):
    """All (style, text, depth) that resolve to `target` given the applied settings `history`
    (oldest first, history[-1] = last week's) and weekly case counts `cases` (cases[-1] = the week just
    reported, shown in the current prompt)."""
    s, w = target
    out = [("explicit", explicit_text(s, w), 0)]
    k = len(history)
    if k >= 1 and tuple(history[-1]) == tuple(target):
        out.append(("continue", "Keep the current school and workplace settings unchanged for the next 7 days.", 1))
    # the settings in force before the most recent change
    if k >= 2:
        last = tuple(history[-1])
        j = k - 2
        while j >= 0 and tuple(history[j]) == last:
            j -= 1
        if j >= 0 and tuple(history[j]) == tuple(target) and tuple(target) != last:
            out.append(("revert", "Return schools and workplaces to the settings that were in place before the "
                                  "most recent change, for the next 7 days.", k - j))
    for n in range(2, min(max_ago, k) + 1):
        if tuple(history[k - n]) == tuple(target):
            out.append(("ago", f"Apply the same school and workplace settings as {n} weeks ago, for the next "
                               f"7 days.", n))
    if len(cases) >= 3:
        rose = cases[-1] > cases[-2] > cases[-3]
        if bool(w) == rose:
            out.append(("conditional", "Close workplaces if reported cases rose in each of the last two weeks; "
                                       f"otherwise keep workplaces open. Schools must be {_word(s)} for the next "
                                       f"7 days.", 2))
    return out


def styled_directive(target, history, cases, seed, cycle, region, mode="mixed"):
    """-> {"style", "text", "depth", "truth": (school_closed, work_closed)}."""
    cands = candidates(target, history, cases)
    if mode == "explicit":
        st, text, depth = cands[0]
    else:
        h = int(hashlib.sha256(f"{seed}|{cycle}|{region}".encode()).hexdigest()[:12], 16)
        rng = random.Random(h)
        by_style = {}
        for c in cands:
            by_style.setdefault(c[0], []).append(c)
        styles = sorted(by_style)
        st = rng.choices(styles, weights=[WEIGHTS[x] for x in styles])[0]
        st, text, depth = rng.choice(by_style[st])
    return {"style": st, "text": text, "depth": depth, "truth": (bool(target[0]), bool(target[1]))}


def target_walk(n_cycles, seed, region, p_change=0.5, start=(False, False)):
    """Synthetic target settings for the directive suite: a random walk over the four settings."""
    h = int(hashlib.sha256(f"walk|{seed}|{region}".encode()).hexdigest()[:12], 16)
    rng = random.Random(h)
    opts = [(False, False), (True, False), (False, True), (True, True)]
    cur, out = tuple(start), []
    for _ in range(n_cycles):
        if rng.random() < p_change:
            cur = rng.choice([o for o in opts if o != cur])
        out.append(cur)
    return out
