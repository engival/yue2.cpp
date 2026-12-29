#!/usr/bin/env python3
# Turns at one score (SPEC_ACE.md section 6, milestone 2), with both models:
#
#	tests/ace_turns.py --yue2 build/yue2 --ar yue2-ar-q8_0.gguf --ace ACE-Music-V1-Flash-lm-BF16.gguf [--gpu N | --cpu] [--keep DIR]
#
#	- every section to YuE2 is a request without "writers", every section to ACE is ace-score;
#	- a mixed score is the opening model's own score up to the first handover;
#	- at every seam, and in every section, both voices have equally many bars, and ACE
#	  changes neither L: nor K: nor the voices.
#
# Eight runs, about two minutes on a desktop card. Exit 0 = every case held.
import argparse, json, os, re, subprocess, sys, tempfile

STYLE = "slow waltz, upright bass, brushed drums, a low female voice"
LYRICS = """[Verse]
Rain on the tin and the kettle is on
All of the lamps in the harbour are gone

[Chorus]
Stay for a while, the water is wide
Stay for a while and wait for the tide

[Verse]
Salt on the window and sand on the floor
Somebody left the wind at the door

[Chorus]
Stay for a while, the water is wide
Stay for a while and wait for the tide
"""

failures = 0


def check(ok, what):
	global failures
	failures += not ok
	print("ok  " if ok else "FAIL", what)


# The number of bars in a line of notes; "Zn" is n bars.
def bars(line):
	line = re.sub(r'"[^"]*"', "", line)
	n = 0
	for bar in re.split(r"[|:\]]*\|[|:\]]*", line):
		rest = re.fullmatch(r"\s*[ZX](\d*)\s*", bar)
		n += int(rest[1] or 1) if rest else bool(bar.strip())
	return n


# The sections of a score, each {name, line, Vocal, Ins}, and the fields and voices after
# the header, each (line, text).
def sections(lines):
	rows, fields, voice, body = [], [], "Vocal", False
	for no, line in enumerate(lines, 1):
		if line.startswith("% "):
			rows.append({"name": line[2:], "line": no, "Vocal": 0, "Ins": 0})
			body = True
		elif line.startswith("V:") and body:
			voice = line[2:].strip()
		elif re.match(r"[A-Za-z]:", line):
			if body:
				fields.append((no, line))
		elif "|" in line and rows:
			rows[-1][voice] = rows[-1].get(voice, 0) + bars(line)
	return rows, fields


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--yue2", required=True)
	p.add_argument("--ar", required=True)
	p.add_argument("--ace", required=True)
	p.add_argument("--gpu", default="0")
	p.add_argument("--cpu", action="store_true")
	p.add_argument("--keep", help="write the requests and scores here instead of a temporary directory")
	a = p.parse_args()
	temp = None if a.keep else tempfile.TemporaryDirectory(prefix="ace_turns.")
	root = a.keep or temp.name
	device = ["--cpu"] if a.cpu else ["--gpu", a.gpu]

	def run(name, writers=None, alone=False):
		out = os.path.join(root, name)
		os.makedirs(out, exist_ok=True)
		request = {"style": STYLE, "lyrics": LYRICS, "seed": 1, "ace": {"language": "en"}}
		if writers:
			request["writers"] = writers
		with open(out + ".json", "w", encoding="utf-8") as f:
			json.dump(request, f)
		cmd = [a.yue2, "ace-score", "-m", a.ace] if alone else \
			[a.yue2, "ar", "-m", a.ar, "--ace", a.ace, "--max-semantic", "50"]
		done = subprocess.run(cmd + ["--request", out + ".json", "--artifacts", out] + device,
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
		if done.returncode != 0:
			sys.exit("%s: exit %d\n%s" % (name, done.returncode, done.stdout.decode(errors="replace")[-3000:]))
		return out

	def read(out, name):
		with open(os.path.join(out, name), "rb") as f:
			return f.read()

	def score(out):
		return read(out, "score.abc").decode().split("\n")

	yue2 = run("yue2")
	ace = run("ace", alone=True)

	every = run("every_yue2", [{"score": "yue2"}, {"section": "chorus", "score": "yue2"}])
	check(all(read(every, f) == read(yue2, f) for f in ("score.abc", "abc_tokens.npy", "semantic.npy")),
		"every section to YuE2 = without \"writers\"")
	every = run("every_ace", [{"score": "ace"}, {"section": "chorus", "score": "ace"}])
	check(all(read(every, f) == read(ace, f) for f in ("score.abc", "ace_plan.yaml")), "every section to ACE = ace-score")

	# Whoever opens hands over at a section it wrote on its own, and gets the next one back.
	for opens, other, alone in (("ace", "yue2", ace), ("yue2", "ace", yue2)):
		names = [r["name"] for r in sections(score(alone))[0]]
		at = len(names) // 2
		writers = [{"score": opens}, {"section": names[at], "nth": names[:at + 1].count(names[at]), "score": other},
			{"section": "*", "score": opens}]
		for name, entries in ((opens + "_opens", writers[:2]), (opens + "_opens_and_returns", writers)):
			out = run(name, entries)
			lines = score(out)
			turns = json.loads(read(out, "writers.json"))["turns"]
			# The second one can end the score in its first section: then there is nothing to give back.
			check(len(turns) > 1 and [t["writer"] for t in turns] == [e["score"] for e in entries][:len(turns)],
				"%s: %s" % (name, ", ".join("%s %d-%d" % (t["writer"], t["first_line"], t["last_line"]) for t in turns)))
			n = turns[0]["last_line"]
			own = score(alone)
			check(lines[:n] == own[:n] and lines != own, "%s: %d lines as %s alone, then another score" % (name, n, opens))

			rows, fields = sections(lines)
			seams = [t["first_line"] - 1 for t in turns[1:]]
			check(all(lines[s - 1].startswith("% ") for s in seams), "%s: a section line before every seam" % name)
			uneven = ["%% %s, line %d: Vocal %d, Ins %d" % (r["name"], r["line"], r["Vocal"], r["Ins"])
				for r in rows if r["Vocal"] != r["Ins"] or len(r) != 4]
			check(rows and not uneven, "%s: as many bars of Vocal as of Ins in %d sections %s" % (name, len(rows), "; ".join(uneven)))
			moved = [f for f in fields if f[1][0] in "LK"]
			check(not moved, "%s: L:, K: and the voices stay %s" % (name, moved or ""))

	print("%s: %d failures" % ("FAIL" if failures else "PASS", failures))
	return failures != 0


if __name__ == "__main__":
	sys.exit(main())
