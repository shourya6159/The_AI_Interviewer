#!/usr/bin/env python3
"""
Generates train.jsonl and test.jsonl for train_interviewer.py.

DEFAULT (--split random): one big pool of unique records, split 90% train / 10% test with two guarantees
  1. every word used anywhere in test.jsonl also appears in train.jsonl (so the model's vocabulary covers the test
     set and the validation loss can actually improve), and
  2. no test record is identical to a train record (the whole JSON line is different).

OPTIONAL (--split holdout): the strict mode where test uses different names, projects, teams, interests, cities and
colleges. The test loss is then dominated by words the model cannot know, so it is NOT suitable for early stopping.

Needs gen_pools.py, gen_projects.py and gen_work.py in the same folder.

  python generate_data_v3.py --out-dir data                     # 99k train + 11k test
  python generate_data_v3.py --n-total 220000 --out-dir data    # bigger
  python generate_data_v3.py --name-placeholder --out-dir data  # q1 says "namehere"; firmware inserts the name
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

from gen_pools import (A_PREFIX, A_PREFIX_SOFT, A_SUFFIX, A_SUFFIX_SOFT, CITIES, COLLEGES, FILLER, GREETS, INTEREST_INTRO, NAMES, OPENERS,
                       PRIORITY_NAMES, PRIORITY_SURNAMES, PROJ_INTRO, Q1_INTEREST, Q1_INTERN, Q1_JOB, Q1_PROJ,
                       SIDE_INTRO, STUDENT_ROLES, SURNAMES, NOVEL_HEADS, NOVEL_PROJECT_ITEMS,
                       NOVEL_INTEREST_Q, NOVEL_INTEREST_ITEMS)
from gen_projects import PROJECTS
from gen_work import COMPANIES, INTERESTS

NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"]
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!]")


def tok(text):
    return TOKEN_RE.findall(text.lower().replace("\u2019", "'"))


def art(phrase):
    return ("an " if phrase[0].lower() in "aeiou" else "a ") + phrase


def years(n):
    return f"{NUM[n]} year" + ("" if n == 1 else "s")


def lower_first(s):
    return s if s.startswith("I ") or s.startswith("I'") else s[0].lower() + s[1:]


# ----------------------------------------------------------------------------- pools and splits
def _content_tokens():
    """Every word used in non-name text. A name that equals one of these would be ambiguous."""
    texts = []
    for p in PROJECTS:
        texts += [p["noun"], *p["intro"]]
        for a, qs in p["items"]:
            texts += [a, *qs]
    for areas in COMPANIES.values():
        for ar in areas:
            texts += [ar["team"], ar["job"]]
            for a, qs in ar["items"]:
                texts += [a, *qs]
    for it in INTERESTS:
        texts.append(it["name"])
        for a, qs in it["items"]:
            texts += [a, *qs]
    for lst in (STUDENT_ROLES, OPENERS, PROJ_INTRO, SIDE_INTRO, INTEREST_INTRO, FILLER, Q1_JOB, Q1_INTERN,
                Q1_PROJ, Q1_INTEREST, GREETS, A_PREFIX, A_SUFFIX, A_PREFIX_SOFT, A_SUFFIX_SOFT):
        texts += lst
    texts += ["NVIDIA", "Texas Instruments", "Tesla"]
    out = set()
    for t in texts:
        out.update(tok(t))
    return out


def build_pools(a):
    rng = random.Random(a.split_seed)
    clash = _content_tokens()

    def clean(items, label):
        keep = [x for x in items if not (set(tok(x)) & clash)]
        if len(keep) != len(items):
            dropped = [x for x in items if x not in keep]
            print(f"note: dropped {len(dropped)} {label} that collide with ordinary words: {dropped}")
        return keep

    names = clean(NAMES, "names")
    surnames = clean(SURNAMES, "surnames")
    cities = clean(CITIES, "cities")

    prio = [n for n in PRIORITY_NAMES if n in names]
    others = [n for n in names if n not in prio]
    rng.shuffle(others)
    need = a.test_names + (a.train_names - len(prio))
    if len(others) < need:
        sys.exit(f"Need {need} non-priority names but only {len(others)} are available.")
    test_names = others[:a.test_names]
    train_names = prio + others[a.test_names:need]

    sprio = [s for s in PRIORITY_SURNAMES if s in surnames]
    sothers = [s for s in surnames if s not in sprio]
    rng.shuffle(sothers)
    k = round(len(sothers) * a.test_frac)
    test_surnames, train_surnames = sothers[:k], sprio + sothers[k:]

    def split_list(items):
        items = list(items)
        rng.shuffle(items)
        k = max(1, round(len(items) * a.test_frac))
        return items[k:], items[:k]

    tr_proj, te_proj = split_list(PROJECTS)
    tr_int, te_int = split_list(INTERESTS)
    tr_col, te_col = split_list(COLLEGES)
    # a city whose name appears inside a college name ("IIT Delhi") must stay on the train side
    college_words = {w for c in COLLEGES for w in tok(c)}
    free = [c for c in cities if not (set(tok(c)) & college_words)]
    shared = [c for c in cities if c not in free]
    rng.shuffle(free)
    k = max(1, round(len(cities) * a.test_frac))
    te_city, tr_city = free[:k], free[k:] + shared
    tr_comp, te_comp = {}, {}
    for c, areas in COMPANIES.items():
        areas = list(areas)
        rng.shuffle(areas)
        te_comp[c], tr_comp[c] = areas[:1], areas[1:]

    pools = {
        "train": dict(names=train_names, priority=prio, surnames=train_surnames, spriority=sprio, projects=tr_proj,
                      companies=tr_comp, interests=tr_int, cities=tr_city, colleges=tr_col),
        "test": dict(names=test_names, priority=[], surnames=test_surnames, spriority=[], projects=te_proj,
                     companies=te_comp, interests=te_int, cities=te_city, colleges=te_col),
    }
    manifest = {s: {"first_names": p["names"], "surnames": p["surnames"],
                    "projects": [x["noun"] for x in p["projects"]],
                    "company_teams": {c: [x["team"] for x in v] for c, v in p["companies"].items()},
                    "interests": [x["name"] for x in p["interests"]],
                    "cities": p["cities"], "colleges": p["colleges"]} for s, p in pools.items()}
    return pools, manifest


# ----------------------------------------------------------------------------- one record
def with_name(q, name, rng):
    r = rng.random()
    if r < 0.65:
        return f"{rng.choice(GREETS).format(n=name)} {q}"
    if r < 0.85:
        return f"{q[:-1]}, {name}?"
    return f"{name}, {lower_first(q)}"


def build_answer(items, rng, soft=False):
    i = rng.randrange(len(items))
    text, qs = items[i]
    if len(items) > 1 and rng.random() < 0.25:
        j = rng.choice([k for k in range(len(items)) if k != i])
        text, qs = text + " " + items[j][0], qs + items[j][1]
    q2 = rng.choice(qs)
    pre = rng.choice(A_PREFIX_SOFT if soft else A_PREFIX)
    a1 = (pre + lower_first(text)) if pre else text
    return a1 + rng.choice(A_SUFFIX_SOFT if soft else A_SUFFIX), q2


def make_record(rng, pool, placeholder, priority_prob):
    if pool["priority"] and rng.random() < priority_prob:
        first = rng.choice(pool["priority"])
    else:
        first = rng.choice(pool["names"])
    if pool["spriority"] and rng.random() < priority_prob:
        last = rng.choice(pool["spriority"])
    else:
        last = rng.choice(pool["surnames"])
    who = f"{first} {last}" if rng.random() < 0.7 else first
    sents = [rng.choice(OPENERS).format(n=who)]
    persona = rng.choices(["proj", "interest", "intern", "job", "novel"], [25, 20, 20, 25, 10])[0]

    def student_sentence():
        s = f"I am {rng.choice(STUDENT_ROLES)}"
        if rng.random() < 0.4 and "student" in s:
            s += f" at {rng.choice(pool['colleges'])}"
        s += "."
        if rng.random() < 0.35:
            s += f" I am from {rng.choice(pool['cities'])}."
        return s

    def pick_area():
        comp = rng.choice(list(pool["companies"]))
        return comp, rng.choice(pool["companies"][comp])

    def novel_word():                    # a word the model can never know: random, used once -> becomes <unk>
        return "zq" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(7))

    if persona == "novel":
        sents.append(student_sentence())
        if rng.random() < 0.65:          # a project made of unseen words -> generic question about the project
            head = rng.choice(NOVEL_HEADS)
            noun = " ".join([novel_word() for _ in range(rng.choice([1, 2, 2, 3]))] + [head])
            p = f"{rng.choice(['built', 'made', 'designed', 'developed', 'created', 'implemented'])} {art(noun)}"
            if rng.random() < 0.4:
                p += " " + rng.choice([f"that can {novel_word()} on its own", f"for {novel_word()} {novel_word()}"])
            sents.append(rng.choice(PROJ_INTRO).format(p=p))
            q = rng.choice(Q1_PROJ).format(noun=head if rng.random() < 0.5 else "project")
            a1, q2 = build_answer(NOVEL_PROJECT_ITEMS, rng)
        else:                            # an interest made of unseen words -> generic question
            sents.append(rng.choice(INTEREST_INTRO).format(i=" ".join(novel_word() for _ in range(2))))
            q = rng.choice(NOVEL_INTEREST_Q)
            a1, q2 = build_answer(NOVEL_INTEREST_ITEMS, rng, soft=True)
        focus = ("novel", (q, a1, q2))
    elif persona == "proj":
        proj = rng.choice(pool["projects"])
        sents += [student_sentence(), rng.choice(PROJ_INTRO).format(p=rng.choice(proj["intro"]))]
        focus = ("proj", proj)
    elif persona == "interest":
        it = rng.choice(pool["interests"])
        sents += [student_sentence(), rng.choice(INTEREST_INTRO).format(i=it["name"])]
        focus = ("interest", it)
    elif persona == "intern":
        comp, area = pick_area()
        m = NUM[rng.randint(2, 6)]
        sents.append(student_sentence())
        sents.append(rng.choice([
            f"I recently completed a {m} month internship at {comp} in the {area['team']} team.",
            f"Last summer I interned at {comp}, where I worked in the {area['team']} team.",
            f"I did a {m} month internship at {comp} in the {area['team']} team."]))
        focus = ("company", comp, area, "intern")
        if rng.random() < 0.4:
            proj = rng.choice(pool["projects"])
            sents.append(rng.choice(SIDE_INTRO).format(p=rng.choice(proj["intro"])))
            if rng.random() < 0.3:
                focus = ("proj", proj)
    else:
        comp, area = pick_area()
        n = rng.randint(1, 7)
        role = art(area["job"])
        if rng.random() < 0.55:
            sents.append(f"I am {role} at {comp}, working in the {area['team']} team.")
            sents.append(f"I have {years(n)} of experience.")
        else:
            sents.append(rng.choice([
                f"I worked at {comp} as {role} for {years(n)}, in the {area['team']} team.",
                f"I spent {years(n)} at {comp} as {role} in the {area['team']} team."]))
        if rng.random() < 0.3:
            sents.append(f"I am based in {rng.choice(pool['cities'])}.")
        focus = ("company", comp, area, "job")
        if rng.random() < 0.35:
            proj = rng.choice(pool["projects"])
            sents.append(rng.choice(SIDE_INTRO).format(p=rng.choice(proj["intro"])))
            if rng.random() < 0.25:
                focus = ("proj", proj)
    if rng.random() < 0.25:
        sents.append(rng.choice(FILLER))

    if focus[0] == "novel":
        q, a1, q2 = focus[1]
    elif focus[0] == "company":
        _, comp, area, kind = focus
        q = rng.choice(Q1_JOB if kind == "job" else Q1_INTERN).format(c=comp, team=area["team"], role=art(area["job"]))
        a1, q2 = build_answer(area["items"], rng)
    elif focus[0] == "proj":
        q = rng.choice(Q1_PROJ).format(noun=focus[1]["noun"])
        a1, q2 = build_answer(focus[1]["items"], rng)
    else:
        q = rng.choice(Q1_INTEREST).format(i=focus[1]["name"])
        a1, q2 = build_answer(focus[1]["items"], rng, soft=True)

    name_token = "namehere" if placeholder else first
    q1 = with_name(q, name_token, rng)
    assert name_token in q1
    return {"intro": " ".join(sents), "q1": q1, "a1": a1, "q2": q2}


def write_split(path, n, rng, pool, placeholder, priority_prob):
    seen, written, attempts = set(), 0, 0
    with open(path, "w", encoding="utf-8") as f:
        while written < n and attempts < n * 30:
            attempts += 1
            line = json.dumps(make_record(rng, pool, placeholder, priority_prob), ensure_ascii=False,
                              separators=(",", ":"))
            h = hashlib.md5(line.encode()).digest()
            if h in seen:
                continue
            seen.add(h)
            f.write(line + "\n")
            written += 1
    if written < n:
        print(f"warning: only {written} unique records could be generated for {path}")
    return written


# ----------------------------------------------------------------------------- independent verification
def verify(train_path, test_path, pools, placeholder):
    def load(p):
        with open(p, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    tr, te = load(train_path), load(test_path)
    tr_tokens, tr_text = set(), []
    tr_q2, tr_qtok = set(), set()
    for r in tr:
        txt = " ".join((r["intro"], r["q1"], r["a1"], r["q2"]))
        tr_tokens.update(tok(txt))
        tr_text.append(r["intro"].lower())
        tr_q2.add(r["q2"])
        tr_qtok.update(tok(r["q1"]))
        tr_qtok.update(tok(r["q2"]))
    big = "\n".join(tr_text)
    problems = []

    te_p = pools["test"]
    for label, items in (("first name", te_p["names"]), ("surname", te_p["surnames"]), ("cit", te_p["cities"])):
        bad = [x for x in items if set(tok(x)) & tr_tokens]
        if bad:
            problems.append(f"test {label}(s) found in train: {bad[:10]}")
    bad = [c for c in te_p["colleges"] if c.lower() in big]
    if bad:
        problems.append(f"test colleges found in train intros: {bad[:5]}")
    bad = [i for p in te_p["projects"] for i in p["intro"] if i.lower() in big]
    if bad:
        problems.append(f"test project intro phrases found in train: {bad[:5]}")
    for r in te:
        if not placeholder and not any(n.lower() in tok(r["q1"]) for n in te_p["names"]):
            problems.append("a test q1 is missing its name")
            break

    te_q2 = {r["q2"] for r in te}
    te_tok = [t for r in te for t in tok(r["q1"]) + tok(r["q2"])]
    oov = sum(1 for t in te_tok if t not in tr_qtok)
    print(f"\nVerification: train {len(tr):,} records, test {len(te):,} records")
    print(f"  test question words never seen in train questions: {oov / len(te_tok):.1%} of tokens"
          + ("" if placeholder else "  (mostly the held-out first names)"))
    print(f"  test follow-up questions (q2) that also occur verbatim in train: "
          f"{len(te_q2 & tr_q2)} of {len(te_q2)} distinct")
    if problems:
        print("  PROBLEMS:")
        for p in problems:
            print("   -", p)
        return False
    print("  OK: no test name, surname, city, college or project appears in train.")
    return True


# ----------------------------------------------------------------------------- random 90/10 split mode
def build_full_pool(a):
    clash = _content_tokens()

    def clean(items, label):
        keep = [x for x in items if not (set(tok(x)) & clash)]
        if len(keep) != len(items):
            print(f"note: dropped {len(items) - len(keep)} {label} that collide with ordinary words")
        return keep

    names, surnames, cities = clean(NAMES, "names"), clean(SURNAMES, "surnames"), clean(CITIES, "cities")
    return dict(names=names, priority=[n for n in PRIORITY_NAMES if n in names], surnames=surnames,
                spriority=[s for s in PRIORITY_SURNAMES if s in surnames], projects=list(PROJECTS),
                companies={c: list(v) for c, v in COMPANIES.items()}, interests=list(INTERESTS),
                cities=cities, colleges=list(COLLEGES))


def record_tokens(r):
    out = set()
    for k in ("intro", "q1", "a1", "q2"):
        out.update(t for t in tok(r[k]) if not (t.startswith("zq") and len(t) == 9))   # random unseen words
    return out


def dump(r):
    return json.dumps(r, ensure_ascii=False, separators=(",", ":"))


def generate_random_split(a):
    pool = build_full_pool(a)
    rng = random.Random(a.seed)
    seen, recs, attempts = set(), [], 0
    while len(recs) < a.n_total and attempts < a.n_total * 30:
        attempts += 1
        r = make_record(rng, pool, a.name_placeholder, a.priority_prob)
        h = hashlib.md5(dump(r).encode()).digest()
        if h in seen:
            continue
        seen.add(h)
        recs.append(r)
    if len(recs) < a.n_total:
        print(f"warning: only {len(recs)} unique records could be generated")
    rng.shuffle(recs)
    n_test = round(len(recs) * a.test_share)
    test, train = recs[:n_test], recs[n_test:]
    train_tokens = set()
    for r in train:
        train_tokens |= record_tokens(r)
    keep, moved = [], []
    for r in test:                       # a test record with a word train has never seen goes to train instead
        (keep if record_tokens(r) <= train_tokens else moved).append(r)
    return train + moved, keep, len(moved)


def verify_random(train, test, moved):
    tr_tokens = set()
    for r in train:
        tr_tokens |= record_tokens(r)
    te_tokens = set()
    for r in test:
        te_tokens |= record_tokens(r)
    tr_lines = {dump(r) for r in train}
    dup = sum(dump(r) in tr_lines for r in test)
    qw, cw = set(), {}
    for r in train:
        qw.update(tok(r["q1"]))
        qw.update(tok(r["q2"]))
        for k in ("intro", "a1"):
            for t in tok(r[k]):
                cw[t] = cw.get(t, 0) + 1
    extra = [w for w, n in cw.items() if n >= 2 and w not in qw and w not in ".,?!"]
    print(f"\nVerification: {len(train):,} train / {len(test):,} test records "
          f"({len(test) / (len(train) + len(test)):.1%} test); {moved} test records moved to train for word coverage")
    print(f"  words in test but not in train: {len(te_tokens - tr_tokens)}  (must be 0)")
    print(f"  test records identical to a train record: {dup}  (must be 0)")
    print(f"  train vocabulary: {len(qw)} question words + {len(extra)} context words "
          f"= about {len(qw) + len(extra) + 4}  -> use --vocab-size {((len(qw) + 255) // 256) * 256 + 256}")
    ok = not (te_tokens - tr_tokens) and dup == 0
    print("  OK" if ok else "  PROBLEM")
    return ok


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "holdout"], default="random")
    ap.add_argument("--n-total", type=int, default=110_000, help="random mode: total unique records before the split")
    ap.add_argument("--test-share", type=float, default=0.10, help="random mode: share of records used as test")
    ap.add_argument("--n-train", type=int, default=100_000, help="holdout mode only")
    ap.add_argument("--n-test", type=int, default=10_000, help="holdout mode only")
    ap.add_argument("--train-names", type=int, default=300, help="holdout mode only")
    ap.add_argument("--test-names", type=int, default=100, help="holdout mode only")
    ap.add_argument("--test-frac", type=float, default=0.25, help="holdout mode only")
    ap.add_argument("--priority-prob", type=float, default=0.05,
                    help="chance that a record uses one of your priority names/surnames")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split-seed", type=int, default=12345, help="holdout mode only")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--name-placeholder", action="store_true",
                    help="write 'namehere' in q1 instead of the real name")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    train_path, test_path = os.path.join(a.out_dir, "train.jsonl"), os.path.join(a.out_dir, "test.jsonl")

    if a.split == "random":
        train, test, moved = generate_random_split(a)
        for path, recs in ((train_path, train), (test_path, test)):
            with open(path, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(dump(r) + "\n")
        sys.exit(0 if verify_random(train, test, moved) else 1)

    pools, manifest = build_pools(a)
    with open(os.path.join(a.out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    write_split(train_path, a.n_train, random.Random(a.seed * 2), pools["train"], a.name_placeholder, a.priority_prob)
    write_split(test_path, a.n_test, random.Random(a.seed * 2 + 1), pools["test"], a.name_placeholder, 0.0)
    sys.exit(0 if verify(train_path, test_path, pools, a.name_placeholder) else 1)


if __name__ == "__main__":
    main()