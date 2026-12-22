"""Make a cluster job log safe for the anonymous supplement.

    python common/scrub_log.py IN.out OUT.log

* Absolute paths are replaced by placeholders: the repository root by <REPO>, the Python environment by <ENV>,
  any other absolute directory by <PATH>.
* Progress bars (carriage-return updates) are reduced to their final state.
* Host names in vLLM/uvicorn lines are replaced by <HOST>.
* With --utc-offset +HH:MM, local timestamps of the form "YYYY-MM-DD HH:MM:SS" are converted to UTC (marked "UTC"),
  so that the log does not reveal the machine's time zone.
Nothing else is changed; the scrubbed log keeps every count and error message.
"""
import datetime as dt, re, sys

TS = re.compile(r"\b(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b(?! ?UTC)")

PBAR = re.compile(r"[^|\n]*?:\s+\d+%\|[^|]*\|[^\]]*\]")
RULES = [
    (re.compile(r"/[\w.\-/]*?/repo/"), "<REPO>/"),
    (re.compile(r"/[\w.\-/]*?/envs/[\w.\-]+/"), "<ENV>/"),
    (re.compile(r"/(?:scratch|home|Users|tmp|private|var|opt|data)/[\w.\-/]*"), "<PATH>"),
    (re.compile(r"\b[a-z]*(?:node|login)\d[\w\-]*\b"), "<HOST>"),
]


def scrub(text, offset=None):
    out = []
    for line in text.split("\n"):
        line = line.rstrip("\r").split("\r")[-1]
        bars = PBAR.findall(line)
        if bars:  # tqdm output written without newlines: keep only the final state of the bar
            line = PBAR.sub("", line) + bars[-1]
        for pat, rep in RULES:
            line = pat.sub(rep, line)
        if offset is not None:
            line = TS.sub(lambda m: (dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") - offset)
                          .strftime("%Y-%m-%d %H:%M:%S") + " UTC", line)
        out.append(line)
    return "\n".join(out).rstrip("\n") + "\n"


if __name__ == "__main__":
    args = sys.argv[1:]
    off = None
    if "--utc-offset" in args:
        i = args.index("--utc-offset"); v = args[i + 1]; del args[i:i + 2]
        sign = -1 if v.startswith("-") else 1; h, m = v.lstrip("+-").split(":")
        off = sign * dt.timedelta(hours=int(h), minutes=int(m))
    src, dst = args
    open(dst, "w").write(scrub(open(src, errors="replace", newline="").read(), off))
