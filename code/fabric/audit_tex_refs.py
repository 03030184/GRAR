import re
import pathlib
from collections import Counter

tex = pathlib.Path(r"e:/GARA-latex 和 进一步修改方向/GARA_latex/GARA_latex.tex").read_text(encoding="utf-8")
labels = re.findall(r"\\label\{([^}]+)\}", tex)
refs = re.findall(r"\\(?:ref|cref|autoref)\{([^}]+)\}", tex)
dup = [k for k, v in Counter(labels).items() if v > 1]
missing = sorted(set(refs) - set(labels))
print("labels", len(labels), "unique", len(set(labels)), "dup", dup)
print("refs", len(refs), "unique", len(set(refs)))
print("missing targets:", missing)
print("unused labels sample:", sorted(set(labels) - set(refs))[:30])
for g in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex):
    p = pathlib.Path(r"e:/GARA-latex 和 进一步修改方向/GARA_latex") / g
    if not p.exists():
        print("MISSING GRAPHIC", g)

print("rev calls", len(re.findall(r"\\rev\{", tex)))
print("exptodo calls", len(re.findall(r"\\exptodo", tex)))
print("textcolor red", len(re.findall(r"\\textcolor\{red\}", tex)))


def balanced(s, start):
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


bad = [m.start() for m in re.finditer(r"\\rev\{", tex) if balanced(tex, m.end() - 1) < 0]
print("unbalanced rev", len(bad))
