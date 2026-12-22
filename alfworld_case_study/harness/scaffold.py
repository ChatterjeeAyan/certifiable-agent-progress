"""Scaffold representation, prompt rendering (manual ChatML), and the fixed proposal meta-prompt.

A scaffold is the text an LLM writes in this exact format:
    REASONING: on|off
    EXAMPLES: 0|1|2
    STRATEGY:
    <free text>
Its description length b(h) = -log2 p_LM(scaffold tokens + <|im_end|> | META_PROMPT) under the fixed
reference model; the whole spec (knobs + text) is therefore paid for by the LLM prior.
"""
import re, json

META_SYSTEM = "You are an expert at designing prompts for language-model agents."

META_PROMPT = """We are building a text-based household agent for the ALFWorld benchmark. In each episode the agent is placed in a room (kitchen, living room, bedroom or bathroom) and given one task of six kinds: put an object somewhere; examine an object under a desk lamp; clean an object (with the sink) and put it somewhere; heat an object (with the microwave) and put it somewhere; cool an object (with the fridge) and put it somewhere; put two objects of the same kind somewhere.

The agent observes text and issues one command per turn. Valid commands look like: go to <receptacle>, open <receptacle>, close <receptacle>, take <object> from <receptacle>, move <object> to <receptacle>, examine <something>, use <lamp>, heat <object> with <microwave>, cool <object> with <fridge>, clean <object> with <sinkbasin>, inventory, look. Objects and receptacles carry numbers (e.g. "apple 1", "countertop 2"). Invalid commands return "Nothing happens." The agent has at most 40 commands per episode.

Write a configuration for this agent in exactly this format:
REASONING: on or off (on = the agent writes a short "Think:" line before each "Action:" line; off = it writes only the action)
EXAMPLES: 0, 1 or 2 (number of solved demonstration episodes of the same task kind shown to the agent)
STRATEGY:
<the strategy instructions given to the agent, at most 150 words>

Write nothing else."""

DEFAULT_BASELINE = "REASONING: off\nEXAMPLES: 0\nSTRATEGY:\nComplete the task."

HARNESS_SYSTEM = """You are an agent acting in a text-based household environment. Each turn you receive an observation and must issue exactly one command.
{format_rule}
Valid command forms: go to <receptacle>, open <receptacle>, close <receptacle>, take <object> from <receptacle>, move <object> to <receptacle>, examine <something>, use <lamp>, heat <object> with <microwave>, cool <object> with <fridge>, clean <object> with <sinkbasin>, inventory, look. Use the exact object and receptacle names with their numbers. You have at most 40 commands.

Strategy:
{strategy}"""

FORMAT_ON = 'Reply with one line "Think: <brief reasoning>" followed by one line "Action: <command>".'
FORMAT_OFF = 'Reply with exactly one line "Action: <command>" and nothing else.'

def parse_scaffold(text):
    t = text.strip()
    m_r = re.search(r"REASONING:\s*(on|off)", t, re.I)
    m_e = re.search(r"EXAMPLES:\s*([0-2])", t, re.I)
    m_s = re.search(r"STRATEGY:\s*(.*)$", t, re.I | re.S)
    ok = bool(m_r and m_e and m_s and m_s.group(1).strip())
    return dict(valid=ok,
                reasoning=(m_r.group(1).lower() == "on") if m_r else False,
                examples=int(m_e.group(1)) if m_e else 0,
                strategy=(m_s.group(1).strip() if m_s else t)[:2000])

def chatml(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"

def demo_text(d, reasoning):
    lines = [d["init"]]
    for a, o in d["steps"]:
        lines.append(f"> {a}\n{o}")
    return "\n".join(lines)

def episode_prefix(sc, init_obs, task_type, demo_bank, assistant_prefix=""):
    """Render system + first user turn; returns string ending with the assistant header."""
    sys_msg = HARNESS_SYSTEM.format(format_rule=FORMAT_ON if sc["reasoning"] else FORMAT_OFF, strategy=sc["strategy"])
    demos = [d for d in demo_bank if d["task_type"] == task_type][: sc["examples"]]
    user = ""
    for i, d in enumerate(demos):
        user += f"Solved example {i+1} (commands are prefixed with '>'):\n{demo_text(d, sc['reasoning'])}\n\n"
    user += ("Now solve this episode.\n" if demos else "") + init_obs
    return chatml("system", sys_msg) + chatml("user", user) + "<|im_start|>assistant\n" + assistant_prefix

def next_turn(obs, assistant_prefix=""):
    # appended after the assistant's <|im_end|> token
    return "\n" + chatml("user", "Observation: " + obs) + "<|im_start|>assistant\n" + assistant_prefix

def meta_prefix(meta_prompt=META_PROMPT, assistant_prefix=""):
    return chatml("system", META_SYSTEM) + chatml("user", meta_prompt) + "<|im_start|>assistant\n" + assistant_prefix
