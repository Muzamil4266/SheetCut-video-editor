"""Picks supporting images for a transcript. Pure math, no AI.
Preview (no video is rendered):

  python image_matcher.py "transcript.json"

Keep it next to edit_common.py.
"""
import argparse, json, math, re
from pathlib import Path

from edit_common import fmt_clock, load_transcript

FOLDER = r"C:\Shoby deathless laptop folder\SheetCut-video-editor\Supporting-images"
SHOW_MS, MIN_GAP_MS, SECONDS_PER_IMAGE = 1600, 1200, 2.5
WEIGHT = {"strong": 3.0, "medium": 2.0, "weak": 0.8}

# never trigger a picture (brand names too: "Amazon" must not show a rainforest)
STOP = set("""a an the and or but if so of to in on at by for from with as is are was were be been being am do does
did done have has had i you he she it we they me my your his her its our their this that these those there here
what which who when where why how not no yes all some any more most other than then just also very can could will
would should may might must get got make made go went come true right well sometimes over last best point part
thing time way level amount every each few much many guess like new one two month months year years day days fact
choice mine choose lot bit end side top look sound life model system amazon ebay apple google""".split())

# abstract words -> something that can be photographed
STAND_INS = {
    "purchase": ["shopping", "shopping cart"], "buy": ["shopping", "shopping cart"],
    "resold": ["shop", "package"], "sell": ["shop", "money"],
    "profit": ["money", "coin", "cash"], "lucrative": ["money", "cash"], "financially": ["money", "wallet"],
    "figure": ["money", "cash"], "business": ["office", "handshake"], "grow": ["plant", "graph"],
    "growing": ["plant", "graph"], "grew": ["plant", "graph"], "obstacle": ["barrier", "wall"],
    "issue": ["warning sign", "stress"], "nut": ["stress"], "fault": ["stress"],
    "home": ["house", "living room"], "house": ["home"], "dream": ["cloud", "sleep"],
    "product": ["box", "package"], "item": ["box", "package"], "delivered": ["delivery", "package"],
    "delivery": ["package", "truck"], "track": ["map", "checklist"], "transparent": ["glass"],
    "pajama": ["bed", "bedroom"], "idea": ["light bulb"], "success": ["trophy"],
}

# figurative words: never match literally, stand-ins still apply
NEVER_LITERAL = {"figure", "grow", "grew", "growing"}


def is_literal(word, before, after):
    if word in NEVER_LITERAL:
        return False
    if word == "driving" and after in ("me", "us", "him", "her", "them"):  # "driving me nuts"
        return False
    if word == "track" and before in ("to", "i", "we", "you"):  # "to track my orders"
        return False
    return True


def singular(word):
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def norm(phrase):
    return " ".join(singular(w) for w in re.findall(r"[a-z]+", phrase.lower()))


PHYSICAL = {"noun.animal", "noun.artifact", "noun.food", "noun.plant", "noun.object", "noun.person", "noun.location"}
TOO_BROAD = set("""entity object whole unit artifact structure device instrumentality container covering
commodity goods organism person location area region substance matter creation""".split())


def parents(word):
    """taxi -> car. Used only when the library has nothing for the word itself."""
    from nltk.corpus import wordnet as wn  # missing nltk / WordNet must stop the run
    synsets = wn.synsets(word, pos=wn.NOUN)
    if not synsets or synsets[0].lexname() not in PHYSICAL:
        return []
    out, syn = [], synsets[0]
    for _ in range(2):
        if not syn.hypernyms():
            break
        syn = syn.hypernyms()[0]
        out += [norm(n.replace("_", " ")) for n in syn.lemma_names()[:2]]
    return [n for n in out if n and n not in TOO_BROAD]


def load_index(folder):
    records = json.loads((Path(folder) / "image_index_clean.json").read_text(encoding="utf-8"))
    blocked_file = Path(folder) / "blocked.txt"  # one filename per line
    blocked = set(blocked_file.read_text(encoding="utf-8-sig").split()) if blocked_file.exists() else set()
    lookup = {}  # word -> {file: weight}
    info = {}
    for r in records:
        if not r["usable"] or r["file"] in blocked:
            continue
        keys = set()
        for level, weight in WEIGHT.items():
            for phrase in r[level]:
                k = norm(phrase)
                if not k:
                    continue
                keys.add(k)
                hits = lookup.setdefault(k, {})
                hits[r["file"]] = max(weight, hits.get(r["file"], 0))
        words = {w for k in keys for w in k.split()} - STOP
        info[r["file"]] = {"words": words, "group": r.get("duplicate_of") or r["file"]}
    return lookup, info


def timed_words(seg):
    """(start_ms, word) pairs. Sentence-level transcripts: times are estimated by word length."""
    if seg.get("words"):
        return [(w["s"], w["w"]) for w in seg["words"]]
    toks = seg["text"].split()
    total = sum(len(t) + 1 for t in toks) or 1
    t, out = float(seg["s"]), []
    for tok in toks:
        out.append((int(t), tok))
        t += (seg["e"] - seg["s"]) * (len(tok) + 1) / total
    return out


def candidates(transcript, lookup, info):
    out = []
    for seg in transcript:
        context = {norm(w) for w in seg["text"].split()} - STOP - {""}
        words = [(t, norm(w)) for t, w in timed_words(seg)]
        for i, (t, word) in enumerate(words):
            pair = f"{word} {words[i + 1][1]}" if i + 1 < len(words) else ""
            tries = [(pair, 1.3, "")] if pair in lookup else []
            if word and word not in STOP:
                before = words[i - 1][1] if i else ""
                after = words[i + 1][1] if i + 1 < len(words) else ""
                if is_literal(word, before, after):
                    tries.append((word, 1.0, ""))
                # "purchased" and "purchases" both reach "purchase"
                for form in (word, word[:-1] if word.endswith("d") else word):
                    tries += [(norm(a), 0.75, form) for a in STAND_INS.get(form, [])]
                if word not in lookup and word not in STAND_INS and is_literal(word, before, after):
                    tries += [(p, 0.5, word) for p in parents(word)]
            for key, factor, via in tries:
                hits = lookup.get(key)
                if not hits:
                    continue
                rarity = math.log(1 + len(info) / len(hits))
                for file, weight in hits.items():
                    overlap = len(context & info[file]["words"])
                    tier = 2 if factor == 0.5 else 1 if via else 0  # exact, stand-in, parent
                    out.append({"t": t, "word": word, "key": key, "via": via, "file": file, "tier": tier,
                                "score": weight * factor * rarity + 1.5 * overlap})
    return out


def match(transcript, total_ms, folder=FOLDER):
    from nltk.corpus import wordnet as wn
    wn.ensure_loaded()  # fail now, not on the first unknown word
    lookup, info = load_index(folder)
    estimated = sum(not seg.get("words") for seg in transcript)
    if estimated:
        print(f"note: {estimated} of {len(transcript)} segments have no word-level timestamps; "
              "word times are estimated by word length.")
    found = candidates(transcript, lookup, info)
    count = max(1, round(total_ms / 1000 / SECONDS_PER_IMAGE))
    slot = total_ms / count
    picks, used = [], set()
    for i in range(count):
        pool = [c for c in found
                if i * slot <= c["t"] < (i + 1) * slot and c["t"] + SHOW_MS <= total_ms
                and info[c["file"]]["group"] not in used
                and all(abs(c["t"] - p["t"]) >= MIN_GAP_MS for p in picks)]
        mid = (i + 0.5) * slot
        if pool:
            pool.sort(key=lambda c: (c["tier"], -(c["score"] - 1.5 * abs(c["t"] - mid) / slot), c["file"]))
        else:
            pool = [c for c in found
                    if c["t"] + SHOW_MS <= total_ms
                    and info[c["file"]]["group"] not in used
                    and all(abs(c["t"] - p["t"]) >= MIN_GAP_MS for p in picks)]
            if not pool:
                pool = [c for c in found
                        if c["t"] + SHOW_MS <= total_ms
                        and all(abs(c["t"] - p["t"]) >= MIN_GAP_MS for p in picks)]
            if not pool:
                continue
            pool.sort(key=lambda c: (abs(c["t"] - mid), c["tier"], -c["score"], c["file"]))
        best = dict(pool[0])
        others = [c["file"] for c in pool[1:] if c["word"] == best["word"] and c["file"] != best["file"]]
        best["others"] = list(dict.fromkeys(others))[:3]
        best["duration_ms"] = SHOW_MS
        picks.append(best)
        used.add(info[best["file"]]["group"])
    return picks, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("--folder", default=FOLDER)
    args = ap.parse_args()
    transcript = load_transcript(args.transcript)
    total_ms = max(s["e"] for s in transcript)
    picks, count = match(transcript, total_ms, args.folder)
    print(f"Video {fmt_clock(total_ms)} | wanted {count} images | picked {len(picks)}\n")
    for p in picks:
        how = f"{p['word']} -> {p['key']}" if p["via"] else p["key"]
        print(f"{fmt_clock(p['t']):>7}  {how:<28} {p['file']}   also: {', '.join(p['others']) or '-'}")
    out = Path(args.transcript).with_name("image_picks.json")
    out.write_text(json.dumps(picks, indent=1), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
