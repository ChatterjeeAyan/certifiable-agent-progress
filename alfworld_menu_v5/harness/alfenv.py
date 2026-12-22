"""Thin docker-free ALFWorld (TextWorld-PDDL) environment wrapper."""
import re
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

_INFOS = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])

class AlfEnv:
    def __init__(self, game):
        self.env = textworld.start(game, request_infos=_INFOS, wrappers=[AlfredDemangler(), AlfredInfos])
    def reset(self):
        gs = self.env.reset()
        self.admissible = list(gs.admissible_commands)
        return gs.feedback.split("-= Welcome to TextWorld, ALFRED! =-")[-1].strip()
    def step(self, action):
        gs, _, done = self.env.step(action)
        self.admissible = list(gs.admissible_commands)
        return gs.feedback.strip(), bool(gs.won), bool(done)
    def close(self):
        try: self.env.close()
        except Exception: pass

_PUT = re.compile(r"^put (.+?) (?:in|on|into|onto|in/on) (.+)$")
def normalize_action(text):
    """Fixed (scaffold-independent) parser: take the last 'Action:' line, else the last non-empty line."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    act = None
    for l in reversed(lines):
        m = re.match(r"^(?:action|act)\s*[:\-]\s*(.*)$", l, flags=re.I)
        if m: act = m.group(1); break
    if act is None:
        act = lines[-1] if lines else ""
        act = re.sub(r"^(?:>\s*)", "", act)
    act = act.strip().strip("`\"' ").rstrip(".").lower()
    act = re.sub(r"\s+", " ", act)
    m = _PUT.match(act)
    if m: act = f"move {m.group(1)} to {m.group(2)}"
    return act
