#!/usr/bin/env python3
# Turns at one score and at the audio codes (SPEC_ACE.md section 6, milestones 2 and 3), with both models:
#
#	tests/ace_turns.py --yue2 build/yue2 --ar yue2-ar-q8_0.gguf --ace ACE-Music-V1-Flash-lm-BF16.gguf [--gpu N | --cpu] [--keep DIR]
#
#	- every section to YuE2 is a request without "writers", every section to ACE is ace-score;
#	- a mixed score is the opening model's own score up to the first handover;
#	- at every seam, and in every section, both voices have equally many bars, and ACE
#	  changes neither L: nor K: nor the voices;
#	- YuE2's codes are its own alone up to the first handover, and a "frame" is obeyed;
#	- ACE plays the opening: YuE2 comes in lead_frames before the place where the cursor finds its section;
#	- a cast by section name is the list of entries that says the same;
#	- a cast split by voice: ACE has every block of the Ins voice, one for each of Vocal's and with as many bars, at a change
#	  of meter too, and YuE2 has all of them once ACE is out of room;
#	- one given score, two casts: the codes are the same up to the first turn that only one
#	  writers.json has (writer and first frame), from the first frame on if they open with different writers, and every section is played by whom the cast names, in order;
#	- "semantic_keep" and a cast: ACE behind codes it was given plays what it played there, and the section they end in goes on;
#	- a template's opening is written on by whom the cast names, and kept codes behind it are kept;
#	- a look for a section that has not begun yet leaves no trace in YuE2's codes;
#	- a section of the lyrics that the score has no label for is found by its words;
#	- the cursor has placed ACE's turn and ACE has no room: YuE2 plays on as from a fresh prefill
#	  of the song so far (both greedy, as the frames that were cut have spent random draws).
#
# Thirty-six runs, about ten minutes on a desktop card. Exit 0 = every case held.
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
	print("ok  " if ok else "FAIL", what, flush=True)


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
	p.add_argument("--part", choices=("turns", "split"), help="only the cast split by voice, or all but that; two cards can share the test")
	p.add_argument("--keep", help="write the requests and scores here instead of a temporary directory")
	a = p.parse_args()
	temp = None if a.keep else tempfile.TemporaryDirectory(prefix="ace_turns.")
	root = a.keep or temp.name
	device = ["--cpu"] if a.cpu else ["--gpu", a.gpu]

	logs = {}

	def run(name, writers=None, alone=False, frames=50, args=(), env=None, more=None, beside=None):
		out = os.path.join(root, name)
		os.makedirs(out, exist_ok=True)
		request = {"style": STYLE, "lyrics": LYRICS, "seed": 1, "ace": {"language": "en"}}
		request.update(more or {})
		if writers:
			request["writers"] = writers
		with open(out + ".json", "w", encoding="utf-8") as f:
			json.dump(request, f)
		cmd = [a.yue2, "ace-score", "-m", a.ace] if alone else \
			[a.yue2, "ar", "-m", a.ar, "--ace", a.ace, "--max-semantic", str(frames)]
		job = ["--request", out + ".json", "--artifacts", out]
		if beside:
			with open(out + "_list.json", "w", encoding="utf-8") as f:
				json.dump([{"request": os.path.abspath(p) + ".json", "artifacts": os.path.abspath(p)} for p in (out, beside)], f)
			job = ["--requests", out + "_list.json", "--parallel", "1"]
		done = subprocess.run(cmd + job + device + list(args),
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
		if done.returncode != 0:
			sys.exit("%s: exit %d\n%s" % (name, done.returncode, done.stdout.decode(errors="replace")[-3000:]))
		logs[name] = done.stdout.decode(errors="replace")
		return out

	def read(out, name):
		with open(os.path.join(out, name), "rb") as f:
			return f.read()

	def score(out):
		return read(out, "score.abc").decode().split("\n")

	# The codes of semantic.npy, each as bytes.
	def codes(out):
		data = read(out, "semantic.npy")
		at = 10 + int.from_bytes(data[8:10], "little")
		size = int(re.search(rb"'descr': '<i(\d)'", data[:at])[1])
		return [data[i:i + size] for i in range(at, len(data), size)]

	# Where the codes of two casts on one score part: at the first turn that only one of them has.
	def split(*took):
		one, other = ({(c["first_frame"], c["writer"]) for c in w["codes"]} for w in took)
		return min(one ^ other)[0]

	yue2 = run("yue2")
	if a.part != "turns":
		# Split by voice. A block is what stands under one V: line: the fields it begins with, its bars and its lines.
		def blocks(lines):
			rows = []
			for line in lines:
				if line.startswith("V:"):
					rows.append({"voice": line[2:].split()[0], "fields": [], "bars": 0, "bad": False})
				elif rows and not line.startswith("%"):
					rows[-1]["fields"] += [line] if re.match(r"[MK]:", line) else []
					rows[-1]["bars"] += bars(line) if "|" in line else 0
					rows[-1]["bad"] |= not line.strip() or not re.search(r"^[MK]:|[A-Ga-gzZ]", line)
			return rows

		both = {"vocal": "yue2", "ins": "ace"}
		text = "\n".join(score(yue2))
		start = text[:text.index("\n% ") + 1]
		meter = start + "% intro\nV: Vocal\nZ2|\nV: Ins\nZ2|\n% verse\nV: Vocal\nM:6/8\nZ2|\nV: Ins\n"
		for name, cast, env, more in (("split", {"intro": "ace", "*": both}, None, None), ("split_all", {"*": both}, None, None),
				("split_meter", {"*": both}, None, {"abc_template": meter + "%%yue2-continue\n"}), ("split_no_room", {"*": both}, {"YUE2_TEST_ACE_LIMIT": "900"}, None)):
			out = run(name, {"score": cast}, env=env, more=more)
			lines = score(out)
			rows = blocks(lines[next(i for i, line in enumerate(lines) if line.startswith("% ")):-1])
			pairs = list(zip(rows[::2], rows[1::2]))
			odd = [k for k, (v, i) in enumerate(pairs) if v["voice"] != "Vocal" or i["voice"] != "Ins" or v["bars"] != i["bars"] or v["fields"] != i["fields"] or i["bad"]]
			w = json.loads(read(out, "writers.json"))
			done = w.get("ins_blocks", {})
			check(len(rows) % 2 == 0 and pairs and not odd, "%s: %d blocks, Ins as Vocal in each %s" % (name, len(pairs), odd or ""))
			check(done.get("written") == sum(t.get("ins_blocks", 0) for t in w["turns"]) and ("yue2_from_line" in done) == (name == "split_no_room"),
				"%s: %s" % (name, done))
			if name == "split_all":
				check(done["written"] == len(pairs), "split_all: every block is ACE's")
			if name == "split_meter":
				check(pairs[1][1]["fields"] == ["M:6/8"], "split_meter: ACE's first block has the new meter")
	if a.part == "split":
		print("%s: %d failures" % ("FAIL" if failures else "PASS", failures))
		return failures != 0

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

	# The codes. The score is YuE2's own in the first of these, so its codes can be compared.
	own = codes(run("yue2_codes", frames=300))
	names = [r["name"] for r in sections(score(yue2))[0]]
	out = run("codes_by_frame", [{"score": "yue2"}, {"section": names[1], "nth": names[:2].count(names[1]), "semantic": "ace", "frame": 100},
		{"section": "*", "semantic": "yue2", "frame": 200}], frames=300)
	mixed = codes(out)
	spans = [(c["writer"], c["first_frame"], c["last_frame"]) for c in json.loads(read(out, "writers.json"))["codes"]]
	check(read(out, "score.abc") == read(yue2, "score.abc"), "codes_by_frame: the score as without \"writers\"")
	check(spans == [("yue2", 0, 99), ("ace", 100, 199), ("yue2", 200, 299)] and len(mixed) == 300, "codes_by_frame: %s" % spans)
	check(mixed[:100] == own[:100] and mixed[100:200] != own[100:200], "codes_by_frame: YuE2's codes as alone up to the handover")

	names = [r["name"] for r in sections(score(ace))[0]]
	if len(names) < 2:
		check(False, "ACE's score has a second section")
	else:
		out = run("codes_by_cursor", [{"score": "ace", "semantic": "ace"},
			{"section": names[1], "nth": names[:2].count(names[1]), "score": "yue2", "semantic": "yue2"}], frames=1500)
		turns = json.loads(read(out, "writers.json"))["codes"]
		check([t["writer"] for t in turns] == ["ace", "yue2"] and turns[1]["placed_by"] == "cursor" and
			turns[1]["heard_frame"] - 12 == turns[1]["first_frame"], "codes_by_cursor: %s" % turns[1:])
		opening = {"intro": "ace", names[0] + " 1": "ace", "*": "yue2"}
		cast = run("cast_as_list", {"score": opening, "semantic": opening}, frames=1500)
		check(all(read(cast, f) == read(out, f) for f in ("score.abc", "abc_tokens.npy", "semantic.npy")), "cast_as_list: as codes_by_cursor")

	given = {"abc": read(yue2, "score.abc").decode()}
	names = [r["name"] for r in sections(score(yue2))[0]]
	odd = "%s %d" % (names[-1], names.count(names[-1]))      # the last section, for one of the casts only
	casts = [{"verse": "ace"}, {"verse": "ace", odd: {"by": "yue2" if names[-1] == "verse" else "ace", "lead_frames": 5}}]
	pair = [run(name, {"semantic": c}, frames=4000, more=given) for name, c in zip(("cast_a", "cast_b"), casts)]
	took = [json.loads(read(out, "writers.json")) for out in pair]
	for name, w in zip(("cast_a", "cast_b"), took):
		who = [e["semantic"] for e in w["entries"]]
		turns = [[e["section"], e["nth"], e["semantic"]] for k, e in enumerate(w["entries"]) if k == 0 or who[k] != who[k - 1]]
		heard = [e["cursor_frame"] for e in w["entries"]]
		check([[c["section"], c["nth"], c["writer"]] for c in w["codes"]] == turns, "%s: %s" % (name,
			", ".join("%s %d %s %d-%d" % (c["section"], c["nth"], c["writer"], c["first_frame"], c["last_frame"]) for c in w["codes"])))
		check(None not in heard and heard == sorted(heard), "%s: every section is heard, in the score's order: %s" % (name, heard))
		check(w["turns"] == [] and all(c["reached"] for c in w["cast"]), "%s: nobody wrote the score" % name)
	one, other = (codes(out) for out in pair)
	first = split(*took)
	check(first > 0 and one[:first] == other[:first] and one[first:first + 25] != other[first:first + 25],
		"cast_a, cast_b: the same codes up to frame %d" % first)
	out = run("cast_c", {"semantic": {"*": "ace" if took[0]["codes"][0]["writer"] == "yue2" else "yue2"}}, frames=300, more=given)
	first = split(took[0], json.loads(read(out, "writers.json")))
	check(first == 0 and codes(out)[:25] != one[:25], "cast_a, cast_c: they open with different writers, first difference %d" % first)

	# Kept codes. ACE behind the codes it was given in cast_a's place plays what it played there; and a cast goes on
	# in the section the kept codes end in.
	aces = [c for c in took[0]["codes"] if c["writer"] == "ace" and c["first_frame"] > 0]
	if aces:
		at, end = aces[0]["first_frame"], aces[0]["last_frame"] + 1
		keep = lambda frames: dict(given, semantic_keep={"file": os.path.abspath(os.path.join(pair[0], "semantic.npy")), "frames": frames})
		out = run("keep_ace", {"semantic": {"*": "ace"}}, frames=end, more=keep(at))
		turns = [[c["writer"], c["first_frame"]] for c in json.loads(read(out, "writers.json"))["codes"]]
		check(turns == [["ace", at]] and codes(out)[:end] == one[:end], "keep_ace: %d kept codes, then ACE's as in cast_a up to %d" % (at, end))
		# In one request: a template's opening bars, YuE2 writes the score on, ACE sings behind the kept codes; as with that score given.
		lines = score(yue2)
		opening = "\n".join(lines[:[i for i, line in enumerate(lines) if line.startswith("% ")][1]] + ["%%yue2-continue", ""])
		more = {"abc_template": opening, "semantic_keep": keep(at)["semantic_keep"]}
		out = run("keep_template", {"semantic": {"*": "ace"}}, frames=at + 200, more=more)
		again = run("keep_given", {"semantic": {"*": "ace"}}, frames=at + 200, more=dict(more, abc=read(out, "score.abc").decode(), abc_template=None))
		check(read(out, "score.abc").decode().startswith(opening[:opening.index("%%yue2")]) and codes(out)[:at] == one[:at] and
			len(codes(out)) == at + 200 and codes(out) == codes(again), "keep_template: score, %d kept codes and ACE's in one request" % at)
		# The same opening, written on in turns: by YuE2 as without "writers", and by ACE, whoever sings behind the kept codes.
		own = run("goes_on_own", frames=at + 50, more=more)
		out = run("goes_on_yue2", {"score": {"*": "yue2"}}, frames=at + 50, more=more)
		check(read(out, "score.abc") == read(own, "score.abc") and codes(out) == codes(own), "goes_on_yue2: as the template alone")
		text = opening[:opening.index("%%yue2")]
		for name, cast in (("goes_on_ace", {"score": {"*": "ace"}}), ("goes_on_both", {"score": {"*": "ace"}, "semantic": {"*": "ace"}}),
				("goes_on_mixed", {"score": {"chorus": "yue2", "*": "ace"}})):
			out = run(name, cast, frames=at + 50, more=more)
			w = json.loads(read(out, "writers.json"))
			ends = [bars(line) for line in score(out) if "|" in line and not line.startswith(("%", "V:"))]
			check(read(out, "score.abc").decode().startswith(text) and w["given_lines"] == text.count("\n") and
				w["turns"][0]["first_line"] == w["given_lines"] + 1 and any(t["writer"] == "ace" for t in w["turns"]) and
				(name != "goes_on_mixed" or len(w["turns"]) > 1) and sum(ends[::2]) == sum(ends[1::2]) and
				codes(out)[:at] == one[:at] and len(codes(out)) == at + 50,
				"%s: %d lines given, %s; %d kept codes" % (name, w["given_lines"], ", ".join("%s %d-%d" % (t["writer"], t["first_line"], t["last_line"]) for t in w["turns"]), at))
		out = run("ace_continue", frames=at + 50, more=dict(more, abc_template=text + "%%ace-continue\n"))
		ace = os.path.join(root, "goes_on_ace")
		check(read(out, "score.abc") == read(ace, "score.abc") and codes(out) == codes(ace), "ace_continue: %%ace-continue is goes_on_ace")
		inside = (at + end) // 2
		out = run("keep_cast", {"semantic": casts[0]}, frames=4000, more=keep(inside))
		turns = json.loads(read(out, "writers.json"))["codes"]
		was = [c["writer"] for c in took[0]["codes"]]
		check(codes(out)[:end - 25] == one[:end - 25], "keep_cast: %d kept codes, then as in cast_a" % inside)
		check([c["writer"] for c in turns] == was[was.index("ace"):] and turns[0]["first_frame"] == inside,
			"keep_cast: %s" % ", ".join("%s %d-%d" % (c["writer"], c["first_frame"], c["last_frame"]) for c in turns))
	else:
		check(False, "keep_ace: cast_a has no turn of ACE's behind the start")

	# Bars of the accompaniment alone, which the score's clock does not count: the cursor looks for the section
	# behind them too early, finds nothing, and nobody can tell from YuE2's codes that it has looked.
	lines = score(yue2)
	label = [i for i, line in enumerate(lines) if line == "%% %s" % names[-1]][-1]
	solo = next(line for line in reversed(lines[:label]) if "|" in line)
	late = {"abc": "\n".join(lines[:label] + ["V: Ins", solo] * 2 + lines[label:])}
	pair = [run(name, {"semantic": c}, frames=4000, more=late) for name, c in (("late_a", {"*": "yue2"}), ("late_b", {odd: "ace"}))]
	first = split(*(json.loads(read(out, "writers.json")) for out in pair))
	one, other = (codes(out) for out in pair)
	check("is not heard in" in logs["late_b"] and "is heard from" in logs["late_b"], "late_b: a look too early, then the place")
	check(one[:first] == other[:first] and one[first:first + 25] != other[first:first + 25], "late_a, late_b: the same codes up to frame %d" % first)

	# The last verse of the lyrics is a bridge now, and the score has no label for one.
	words = {"abc": given["abc"], "lyrics": "[Bridge]".join(LYRICS.rsplit("[Verse]", 1))}
	own = codes(run("bridge_alone", frames=4000, more=words))
	out = run("bridge", {"semantic": {"bridge": "ace"}}, frames=4000, more=words)
	w = json.loads(read(out, "writers.json"))
	at = [e for e in w["entries"] if e["section"] == "bridge"]
	turn = [c for c in w["codes"] if c["writer"] == "ace"]
	check(len(at) == 1 and at[0]["found_by"] == "map" and len(turn) == 1 and turn[0]["placed_by"] == "cursor", "bridge: found by its words: %s" % at)
	if turn:
		first = turn[0]["first_frame"]
		check(codes(out)[:first] == own[:first], "bridge: YuE2's codes as without \"writers\" up to frame %d" % first)
		with open(os.path.join(out, "score_map.json"), encoding="utf-8") as f:
			place = next(s for s in json.load(f)["sections"] if s["tag"] == "Bridge")
		check([at[0]["line"], at[0]["bar"]] == [place["score_line"], place["bar"]], "bridge: line %d, bar %d as in score_map.json" % (at[0]["line"], at[0]["bar"]))

	# The longest prefix of a list decides how many tokens are read at once, and that moves the
	# logits a little: the same second song beside both makes the two alike.
	greedy = ["--greedy"]
	own = os.path.join(root, "yue2_codes")
	long = os.path.join(root, "long")
	with open(long + ".json", "w", encoding="utf-8") as f:
		json.dump({"style": STYLE, "lyrics": LYRICS, "seed": 1, "abc": read(own, "score.abc").decode(),
			"semantic_keep": {"file": os.path.abspath(os.path.join(own, "semantic.npy")), "frames": 300}}, f)
	names = [r["name"] for r in sections(score(run("greedy", args=greedy)))[0]]
	out = run("no_room", [{"score": "yue2"}, {"section": names[1], "nth": names[:2].count(names[1]), "semantic": "ace"}],
		frames=700, args=greedy, env={"YUE2_TEST_ACE_FRAMES": "1"}, beside=long)
	found = re.search(r"change hands at (\d+)", logs["no_room"])
	check(bool(found), "no_room: the cursor places the turn")
	if found:
		at = int(found[1])
		kept = run("kept", frames=700, args=greedy, beside=long, more={"abc": read(out, "score.abc").decode(),
			"semantic_keep": {"file": os.path.abspath(os.path.join(out, "semantic.npy")), "frames": at}})
		turns = json.loads(read(out, "writers.json"))["codes"]
		check([t["writer"] for t in turns] == ["yue2"], "no_room: all codes YuE2's")
		check(len(codes(out)) > at + 100 and codes(out) == codes(kept), "no_room: %d codes, from %d on as after a fresh prefill"
			% (len(codes(out)), at))

	print("%s: %d failures" % ("FAIL" if failures else "PASS", failures))
	return failures != 0


if __name__ == "__main__":
	sys.exit(main())
