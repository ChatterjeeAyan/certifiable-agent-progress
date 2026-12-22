"""Study A5: the 16-configuration menu, prompt rendering (manual Qwen ChatML) and the text serialization
used for LM pricing. Fixed before any pool outcome (see prereg/preregistration_a5.md).

A configuration is four binary knobs (bit order = config index bits):
  bit0 EXAMPLES   0 | 2   solved demonstrations of the same task type (valid_unseen scenes, disjoint from the pool)
  bit1 REASONING  off | on   a "Think:" line before each "Action:" line
  bit2 VALIDCMDS  off | on   the list of currently valid commands is appended to every observation
  bit3 STRATEGY   generic | expert   "Complete the task." or the fixed expert-style strategy below
The default (config 0) has every knob off. Uniform prior over the 16 configurations: b = 4 bits.
"""

GENERIC = "Complete the task."
EXPERT = ("First identify the target object, any required treatment (clean, heat, cool, or examine under a lamp) and the "
          "destination. Search likely receptacles one at a time: go to each, open it if it is closed, and read what is "
          "inside. When you see the target object, take it. Apply the treatment with the sink basin, microwave or fridge, "
          "then go to the destination and move the object there. For two objects, repeat the search for the second one. "
          "Never repeat a command that returned \"Nothing happens.\"; try a different command instead.")

MAX_STEPS = 40

def config(idx):
    assert 0 <= idx < 16
    return dict(idx=idx, examples=2 if idx & 1 else 0, reasoning=bool(idx & 2), validcmds=bool(idx & 4),
                strategy=EXPERT if idx & 8 else GENERIC, cid=f"c{idx:02d}")

CONFIGS = [config(i) for i in range(16)]
DEFAULT = CONFIGS[0]

HARNESS_SYSTEM = """You are an agent acting in a text-based household environment. Each turn you receive an observation and must issue exactly one command.
{format_rule}
Valid command forms: go to <receptacle>, open <receptacle>, close <receptacle>, take <object> from <receptacle>, move <object> to <receptacle>, examine <something>, use <lamp>, heat <object> with <microwave>, cool <object> with <fridge>, clean <object> with <sinkbasin>, inventory, look. Use the exact object and receptacle names with their numbers. You have at most 40 commands.

Strategy:
{strategy}"""

FORMAT_ON = 'Reply with one line "Think: <brief reasoning>" followed by one line "Action: <command>".'
FORMAT_OFF = 'Reply with exactly one line "Action: <command>" and nothing else.'


def chatml(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def demo_text(d):
    lines = [d["init"]]
    for a, o in d["steps"]:
        lines.append(f"> {a}\n{o}")
    return "\n".join(lines)


def with_cmds(obs, cfg, admissible):
    if not cfg["validcmds"]:
        return obs
    cmds = [c for c in admissible if c not in ("help",)]
    return obs + "\nValid commands: " + ", ".join(cmds)


def episode_prefix(cfg, init_obs, task_type, demo_bank, admissible):
    sys_msg = HARNESS_SYSTEM.format(format_rule=FORMAT_ON if cfg["reasoning"] else FORMAT_OFF, strategy=cfg["strategy"])
    demos = [d for d in demo_bank if d["task_type"] == task_type][: cfg["examples"]]
    user = ""
    for i, d in enumerate(demos):
        user += f"Solved example {i+1} (commands are prefixed with '>'):\n{demo_text(d)}\n\n"
    user += ("Now solve this episode.\n" if demos else "") + with_cmds(init_obs, cfg, admissible)
    return chatml("system", sys_msg) + chatml("user", user) + "<|im_start|>assistant\n"


def next_turn(obs, cfg, admissible):
    return "<|im_end|>\n" + chatml("user", "Observation: " + with_cmds(obs, cfg, admissible)) + "<|im_start|>assistant\n"


# ------------------------------------------------------------------ text serialization for the LM price
META_SYSTEM = "You are an expert at designing prompts for language-model agents."

META_PROMPT_A5 = """We are building a text-based household agent for the ALFWorld benchmark. In each episode the agent is placed in a room (kitchen, living room, bedroom or bathroom) and given one task of six kinds: put an object somewhere; examine an object under a desk lamp; clean an object (with the sink) and put it somewhere; heat an object (with the microwave) and put it somewhere; cool an object (with the fridge) and put it somewhere; put two objects of the same kind somewhere.

The agent observes text and issues one command per turn. Valid commands look like: go to <receptacle>, open <receptacle>, close <receptacle>, take <object> from <receptacle>, move <object> to <receptacle>, examine <something>, use <lamp>, heat <object> with <microwave>, cool <object> with <fridge>, clean <object> with <sinkbasin>, inventory, look. Objects and receptacles carry numbers (e.g. "apple 1", "countertop 2"). Invalid commands return "Nothing happens." The agent has at most 40 commands per episode.

Write a configuration for this agent in exactly this format:
REASONING: on or off (on = the agent writes a short "Think:" line before each "Action:" line; off = it writes only the action)
EXAMPLES: 0 or 2 (number of solved demonstration episodes of the same task kind shown to the agent)
VALID COMMANDS: on or off (on = the list of currently valid commands is appended to every observation)
STRATEGY:
<the strategy instructions given to the agent, at most 150 words>

Write nothing else."""


def serialize(cfg):
    return (f"REASONING: {'on' if cfg['reasoning'] else 'off'}\nEXAMPLES: {cfg['examples']}\n"
            f"VALID COMMANDS: {'on' if cfg['validcmds'] else 'off'}\nSTRATEGY:\n{cfg['strategy']}")


def meta_prefix():
    return chatml("system", META_SYSTEM) + chatml("user", META_PROMPT_A5) + "<|im_start|>assistant\n"
