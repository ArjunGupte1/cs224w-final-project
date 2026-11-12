"""Prompt pool for the Gemma-3-1B attribution-graph / knockout dataset (v2).

Each record: {id, family, subfamily, prompt, select, candidates:[{answer, foil, counterfactual_prompt}], meta}
The label metric is m(x) = logit(answer) - logit(foil); the foil is the answer of a minimally changed
counterfactual prompt. The pool is over-generated; scripts/gemma3/resolve_prompts.py runs the model and
  * picks one candidate per record:  select="only"        the single candidate (IOI)
                                     select="max_answer"  the candidate whose answer has the highest logit
                                                          (SVA: is/are vs was/were vs has/have)
                                     select="max_foil"    the highest-logit foil = confusable foil
                                                          (facts, antonyms, multi-hop)
  * drops records that fail the single-token / margin / counterfactual checks.

Usage: python scripts/gemma3/make_prompts_v2.py --out data/pool_v2.jsonl
"""

import argparse
import json
import random

# ================================================================= subject-verb agreement
PEOPLE = [("author", "authors"), ("teacher", "teachers"), ("doctor", "doctors"), ("student", "students"),
          ("farmer", "farmers"), ("singer", "singers"), ("pilot", "pilots"), ("lawyer", "lawyers"),
          ("officer", "officers"), ("manager", "managers"), ("child", "children"), ("woman", "women"),
          ("man", "men"), ("girl", "girls"), ("boy", "boys"), ("friend", "friends"),
          ("neighbor", "neighbors"), ("player", "players"), ("worker", "workers"), ("nurse", "nurses"),
          ("judge", "judges"), ("senator", "senators"), ("king", "kings"), ("actor", "actors"),
          ("artist", "artists"), ("engineer", "engineers"), ("scientist", "scientists"),
          ("customer", "customers"), ("driver", "drivers"), ("soldier", "soldiers"), ("chef", "chefs"),
          ("dancer", "dancers"), ("writer", "writers"), ("painter", "painters"), ("sailor", "sailors"),
          ("professor", "professors"), ("priest", "priests"), ("baker", "bakers"), ("coach", "coaches"),
          ("clerk", "clerks")]
THINGS = [("key", "keys"), ("book", "books"), ("car", "cars"), ("house", "houses"), ("letter", "letters"),
          ("painting", "paintings"), ("window", "windows"), ("dog", "dogs"), ("cat", "cats"),
          ("horse", "horses"), ("bird", "birds"), ("chair", "chairs"), ("bottle", "bottles"),
          ("box", "boxes"), ("picture", "pictures"), ("flower", "flowers"), ("boat", "boats"),
          ("lamp", "lamps"), ("statue", "statues"), ("truck", "trucks")]
SUBJECTS = PEOPLE + THINGS
ADJ = [None, None, None, "old", "new", "famous", "local", "other", "small", "quiet"]
PP_ATTRACTORS = [("cabinet", "cabinets"), ("table", "tables"), ("door", "doors"), ("garden", "gardens"),
                 ("building", "buildings"), ("bridge", "bridges"), ("school", "schools"),
                 ("station", "stations"), ("museum", "museums"), ("tree", "trees"), ("river", "rivers"),
                 ("office", "offices"), ("guard", "guards"), ("parent", "parents"), ("client", "clients"),
                 ("visitor", "visitors"), ("wall", "walls"), ("shop", "shops"), ("fence", "fences"),
                 ("tourist", "tourists")]
RC_ATTRACTORS = [("guard", "guards"), ("parent", "parents"), ("client", "clients"), ("visitor", "visitors"),
                 ("tourist", "tourists"), ("critic", "critics"), ("reporter", "reporters"),
                 ("banker", "bankers"), ("mayor", "mayors"), ("captain", "captains")]
PREPS = ["near the", "behind the", "next to the", "beside the", "in front of the", "across from the",
         "close to the", "far from the"]
RC_VERBS = ["saw", "liked", "noticed", "admired", "praised", "mentioned", "described", "photographed",
            "remembered", "visited"]
VERB_PAIRS = [(" is", " are"), (" was", " were"), (" has", " have")]  # (singular, plural)


def sva_prompt(structure, adj, subj, s_num, att, a_num, prep, rc_verb):
    s = subj[0] if s_num == "sg" else subj[1]
    if adj:
        s = f"{adj} {s}"
    a = att[0] if a_num == "sg" else att[1]
    if structure == "simple":
        return f"The {s}"
    if structure == "across_pp":
        return f"The {s} {prep} {a}"
    return f"The {s} that the {a} {rc_verb}"


def make_sva(rng, n_by_structure):
    out, seen = [], set()
    for structure, n in n_by_structure.items():
        k = 0
        while k < n:
            subj = rng.choice(SUBJECTS)
            att = rng.choice(RC_ATTRACTORS if structure == "across_rc" else PP_ATTRACTORS)
            if att[0] == subj[0]:
                continue
            adj = rng.choice(ADJ)
            s_num, a_num = rng.choice(["sg", "pl"]), rng.choice(["sg", "pl"])
            prep, rc_verb = rng.choice(PREPS), rng.choice(RC_VERBS)
            flip = "pl" if s_num == "sg" else "sg"
            args = (att, a_num, prep, rc_verb)
            prompt = sva_prompt(structure, adj, subj, s_num, *args)
            if prompt in seen:
                continue
            seen.add(prompt)
            k += 1
            cf = sva_prompt(structure, adj, subj, flip, *args)
            i, j = (0, 1) if s_num == "sg" else (1, 0)
            out.append({"family": "sva", "subfamily": structure, "prompt": prompt, "select": "max_answer",
                        "candidates": [{"answer": p[i], "foil": p[j], "counterfactual_prompt": cf}
                                       for p in VERB_PAIRS],
                        "meta": {"subject_number": s_num,
                                 "attractor_number": a_num if structure != "simple" else None,
                                 "attractor_mismatch": (a_num != s_num) if structure != "simple" else None}})
    rng.shuffle(out)
    return out


# ================================================================= indirect object identification
NAMES = ["John", "Mary", "Tom", "James", "Sarah", "David", "Michael", "Anna", "Robert", "Emily", "Daniel",
         "Laura", "Peter", "Alice", "Paul", "Emma", "Mark", "Lisa", "Kevin", "Rachel", "Brian", "Susan",
         "Steven", "Karen", "George", "Helen", "Jack", "Julia", "Henry", "Grace", "Simon", "Kate",
         "Martin", "Lucy", "Adam", "Jane", "Charles", "Maria", "Frank", "Ruth"]
PLACES = ["store", "park", "school", "restaurant", "office", "garden", "hospital", "station", "library",
          "beach", "market", "museum"]
OBJECTS = ["drink", "book", "ring", "letter", "gift", "ball", "bone", "key", "pen", "flower", "ticket",
           "basket"]
IOI_TEMPLATES = {
    "when_went": "When {A} and {B} went to the {place}, {S} gave a {obj} to",
    "then_went": "Then, {A} and {B} went to the {place}. {S} gave a {obj} to",
    "after_went": "After {A} and {B} went to the {place}, {S} gave a {obj} to",
    "while_working": "While {A} and {B} were working at the {place}, {S} gave a {obj} to",
    "fun_at": "{A} and {B} had a lot of fun at the {place}. {S} gave a {obj} to",
    "decided": "When {A} and {B} got a {obj} at the {place}, {S} decided to give it to",
    "said_to": "Then, {A} and {B} had a long argument at the {place}, and afterwards {S} said to",
    "friends": "The friends {A} and {B} talked at the {place} for an hour. Then {S} handed a {obj} to",
}


def make_ioi(rng, n):
    out, seen = [], set()
    keys = list(IOI_TEMPLATES)
    while len(out) < n:
        t = keys[len(out) % len(keys)]
        io, s = rng.sample(NAMES, 2)
        order = rng.choice(["ABBA", "BABA"])  # ABBA: IO first, S second, S repeated
        A, B = (io, s) if order == "ABBA" else (s, io)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
        prompt = IOI_TEMPLATES[t].format(A=A, B=B, S=s, place=place, obj=obj)
        if prompt in seen:
            continue
        seen.add(prompt)
        cf = IOI_TEMPLATES[t].format(A=A, B=B, S=io, place=place, obj=obj)  # repeated name swapped
        out.append({"family": "ioi", "subfamily": t, "prompt": prompt, "select": "only",
                    "candidates": [{"answer": " " + io, "foil": " " + s, "counterfactual_prompt": cf}],
                    "meta": {"io": io, "s": s, "order": order}})
    return out


# ================================================================= single-hop facts
CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo",
    "the United Kingdom": "London", "Russia": "Moscow", "Egypt": "Cairo", "Canada": "Ottawa",
    "Australia": "Canberra", "China": "Beijing", "Peru": "Lima", "Portugal": "Lisbon", "Greece": "Athens",
    "Austria": "Vienna", "Hungary": "Budapest", "Poland": "Warsaw", "Sweden": "Stockholm", "Norway": "Oslo",
    "Finland": "Helsinki", "Denmark": "Copenhagen", "Ireland": "Dublin", "the Netherlands": "Amsterdam",
    "Belgium": "Brussels", "Switzerland": "Bern", "the Czech Republic": "Prague", "Romania": "Bucharest",
    "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb", "Ukraine": "Kyiv", "Turkey": "Ankara",
    "Iran": "Tehran", "Iraq": "Baghdad", "Saudi Arabia": "Riyadh", "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka", "Thailand": "Bangkok", "Vietnam": "Hanoi", "Indonesia": "Jakarta",
    "the Philippines": "Manila", "South Korea": "Seoul", "North Korea": "Pyongyang", "Kenya": "Nairobi",
    "Nigeria": "Abuja", "Ghana": "Accra", "Morocco": "Rabat", "Algeria": "Algiers", "Tunisia": "Tunis",
    "Libya": "Tripoli", "Sudan": "Khartoum", "Chile": "Santiago", "Venezuela": "Caracas", "Cuba": "Havana",
    "Jamaica": "Kingston", "Afghanistan": "Kabul", "Syria": "Damascus", "Lebanon": "Beirut",
    "Jordan": "Amman", "Qatar": "Doha", "Nepal": "Kathmandu", "Uganda": "Kampala", "Zimbabwe": "Harare",
    "Senegal": "Dakar", "Iceland": "Reykjavik", "Estonia": "Tallinn", "Latvia": "Riga",
    "Lithuania": "Vilnius", "Slovakia": "Bratislava", "Belarus": "Minsk", "Georgia": "Tbilisi",
    "Armenia": "Yerevan", "Azerbaijan": "Baku", "Uzbekistan": "Tashkent", "New Zealand": "Wellington",
    "Ecuador": "Quito", "Uruguay": "Montevideo", "Taiwan": "Taipei", "Oman": "Muscat", "Angola": "Luanda",
    "Zambia": "Lusaka", "Mozambique": "Maputo", "Mali": "Bamako", "Rwanda": "Kigali", "Laos": "Vientiane",
}
LANGUAGES = {  # one clearly dominant / official language
    "France": "French", "Germany": "German", "Italy": "Italian", "Spain": "Spanish", "Japan": "Japanese",
    "Russia": "Russian", "China": "Chinese", "Portugal": "Portuguese", "Greece": "Greek",
    "Hungary": "Hungarian", "Poland": "Polish", "Sweden": "Swedish", "Norway": "Norwegian",
    "Finland": "Finnish", "Denmark": "Danish", "the Netherlands": "Dutch", "Romania": "Romanian",
    "Bulgaria": "Bulgarian", "Serbia": "Serbian", "Croatia": "Croatian", "Ukraine": "Ukrainian",
    "Turkey": "Turkish", "Iran": "Persian", "Thailand": "Thai", "Vietnam": "Vietnamese",
    "Indonesia": "Indonesian", "South Korea": "Korean", "Egypt": "Arabic", "Saudi Arabia": "Arabic",
    "Brazil": "Portuguese", "Mexico": "Spanish", "Argentina": "Spanish", "Australia": "English",
    "the United Kingdom": "English", "Israel": "Hebrew", "Iceland": "Icelandic", "Estonia": "Estonian",
    "Latvia": "Latvian", "Lithuania": "Lithuanian", "Slovakia": "Slovak", "the Czech Republic": "Czech",
    "Armenia": "Armenian", "Georgia": "Georgian", "Mongolia": "Mongolian", "Nepal": "Nepali",
    "Bangladesh": "Bengali", "Cambodia": "Khmer", "Albania": "Albanian", "Slovenia": "Slovenian",
    "Austria": "German", "Chile": "Spanish", "Colombia": "Spanish", "Cuba": "Spanish", "Peru": "Spanish",
    "Syria": "Arabic", "Iraq": "Arabic", "Morocco": "Arabic",
}
CONTINENTS = {
    "France": "Europe", "Germany": "Europe", "Italy": "Europe", "Spain": "Europe", "Poland": "Europe",
    "Sweden": "Europe", "Norway": "Europe", "Greece": "Europe", "Portugal": "Europe", "Austria": "Europe",
    "Hungary": "Europe", "Ireland": "Europe", "Belgium": "Europe", "Denmark": "Europe",
    "Finland": "Europe", "Romania": "Europe", "Ukraine": "Europe", "Switzerland": "Europe",
    "Japan": "Asia", "China": "Asia", "India": "Asia", "Thailand": "Asia", "Vietnam": "Asia",
    "Indonesia": "Asia", "Pakistan": "Asia", "Bangladesh": "Asia", "Nepal": "Asia", "Mongolia": "Asia",
    "South Korea": "Asia", "Iran": "Asia", "Iraq": "Asia", "Malaysia": "Asia", "Cambodia": "Asia",
    "Kenya": "Africa", "Nigeria": "Africa", "Ghana": "Africa", "Egypt": "Africa", "Morocco": "Africa",
    "Ethiopia": "Africa", "Uganda": "Africa", "Zimbabwe": "Africa", "Senegal": "Africa",
    "Tanzania": "Africa", "Angola": "Africa", "Zambia": "Africa", "Mali": "Africa", "Sudan": "Africa",
    "Algeria": "Africa", "Tunisia": "Africa", "Rwanda": "Africa", "Cameroon": "Africa",
}
# (South/North America and Oceania are left out: "South America" is two tokens, "America" is ambiguous.)
CURRENCIES = {
    "Japan": "yen", "the United Kingdom": "pound", "Russia": "ruble", "India": "rupee", "China": "yuan",
    "Mexico": "peso", "Switzerland": "franc", "South Korea": "won", "Thailand": "baht",
    "Sweden": "krona", "Turkey": "lira", "Israel": "shekel", "Brazil": "real", "South Africa": "rand",
    "Germany": "euro", "France": "euro", "Italy": "euro", "Spain": "euro", "the United States": "dollar",
    "Canada": "dollar", "Australia": "dollar", "Pakistan": "rupee", "Argentina": "peso",
    "the Philippines": "peso", "Saudi Arabia": "riyal", "Iran": "rial", "Vietnam": "dong",
    "Denmark": "krone", "Norway": "krone", "Hungary": "forint", "Ukraine": "hryvnia",
    "Indonesia": "rupiah", "Malaysia": "ringgit", "Egypt": "pound", "Kenya": "shilling",
    "Bangladesh": "taka", "Peru": "sol", "Chile": "peso", "Colombia": "peso",
}


def cap(c):
    return c[0].upper() + c[1:]


RELATIONS = {
    # relation: (subject -> answer, {template name: fn(subject) -> prompt})
    "capital": (CAPITALS, {
        "capital_of": lambda c: f"The capital of {c} is",
        "capital_city_of": lambda c: f"The capital city of {c} is",
        "possessive": lambda c: f"{cap(c)}'s capital city is",
        "qa": lambda c: f"Q: What is the capital of {c}?\nA:",
        "is_named": lambda c: f"The capital of {c} is the city of",
    }),
    "country_of_capital": ({v: k for k, v in CAPITALS.items() if not k.startswith("the ") and " " not in k}, {
        "is_capital_of": lambda x: f"{x} is the capital of",
        "city_in": lambda x: f"The city of {x} is located in the country of",
        "qa": lambda x: f"Q: Which country is {x} the capital of?\nA:",
    }),
    "language": (LANGUAGES, {
        "official": lambda c: f"The official language of {c} is",
        "main_spoken": lambda c: f"The main language spoken in {c} is",
        "people_speak": lambda c: f"Most people in {c} speak",
        "qa": lambda c: f"Q: What language do people speak in {c}?\nA:",
    }),
    "continent": (CONTINENTS, {
        "continent_of": lambda c: f"{cap(c)} is a country on the continent of",
        "located_in": lambda c: f"{cap(c)} is a country located in",
        "qa": lambda c: f"Q: Which continent is {c} in?\nA:",
    }),
    "currency": (CURRENCIES, {
        "currency_of": lambda c: f"The currency of {c} is the",
        "money_called": lambda c: f"The money used in {c} is called the",
    }),
}


def make_relation_family(family, relations, shuffle_rng):
    """All subject x template prompts; candidates = every other distinct answer of the relation."""
    out = []
    for rel, (table, templates) in relations.items():
        for tname, fn in templates.items():
            cf_subject = {}  # one counterfactual subject per distinct answer (first listed)
            for s, a in table.items():
                cf_subject.setdefault(a, s)
            for s, a in table.items():
                cands = [{"answer": " " + a, "foil": " " + a2, "counterfactual_prompt": fn(s2)}
                         for a2, s2 in cf_subject.items() if a2 != a]
                out.append({"family": family, "subfamily": f"{rel}/{tname}", "prompt": fn(s),
                            "select": "max_foil", "candidates": cands,
                            "meta": {"relation": rel, "subject": s}})
    shuffle_rng.shuffle(out)
    return out


# ================================================================= antonyms (few-shot)
_ANT = [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("open", "closed"),
        ("light", "dark"), ("happy", "sad"), ("rich", "poor"), ("young", "old"), ("early", "late"),
        ("high", "low"), ("long", "short"), ("hard", "soft"), ("wet", "dry"), ("full", "empty"),
        ("strong", "weak"), ("clean", "dirty"), ("love", "hate"), ("day", "night"), ("in", "out"),
        ("true", "false"), ("good", "bad"), ("left", "right"), ("win", "lose"), ("before", "after"),
        ("thick", "thin"), ("push", "pull"), ("black", "white"), ("north", "south"), ("east", "west"),
        ("male", "female"), ("alive", "dead"), ("buy", "sell"), ("front", "back"), ("top", "bottom"),
        ("first", "last"), ("inside", "outside"), ("loud", "quiet"), ("near", "far"),
        ("wide", "narrow"), ("deep", "shallow"), ("sharp", "dull"), ("sweet", "sour"),
        ("cheap", "expensive"), ("safe", "dangerous"), ("simple", "complex"), ("begin", "end"),
        ("arrive", "leave"), ("more", "less"), ("always", "never"), ("above", "below"),
        ("war", "peace"), ("friend", "enemy"), ("question", "answer"), ("summer", "winter"),
        ("accept", "reject"), ("increase", "decrease"), ("victory", "defeat"), ("maximum", "minimum"),
        ("positive", "negative"), ("past", "future")]
ANTONYMS = _ANT + [(b, a) for a, b in _ANT]  # both directions
ANT_TEMPLATES = {
    "opposite_of": ("The opposite of {w} is {a}.", "The opposite of {w} is"),
    "arrow": ("{w} -> {a}", "{w} ->"),
    "antonym_of": ("The antonym of \"{w}\" is \"{a}\".", "The antonym of \"{w}\" is \""),
}


def make_antonyms(rng, n):
    out, seen = [], set()
    tnames = list(ANT_TEMPLATES)
    while len(out) < n:
        t = tnames[len(out) % len(tnames)]
        shot_t, query_t = ANT_TEMPLATES[t]
        w, a = rng.choice(ANTONYMS)
        shots = rng.sample([p for p in _ANT if w not in p and a not in p], 3)
        shots = [p if rng.random() < 0.5 else (p[1], p[0]) for p in shots]
        sep = "\n" if t == "arrow" else " "
        prefix = sep.join(shot_t.format(w=x, a=y) for x, y in shots) + sep

        def q(word):
            return prefix + query_t.format(w=word)

        prompt = q(w)
        if prompt in seen:
            continue
        seen.add(prompt)
        used = {x for p in shots for x in p} | {w, a}
        lead = "" if t == "antonym_of" else " "  # after an opening quote there is no space
        cands = [{"answer": lead + a, "foil": lead + a2, "counterfactual_prompt": q(w2)}
                 for w2, a2 in ANTONYMS if a2 not in used and w2 not in used]
        out.append({"family": "antonyms", "subfamily": t, "prompt": prompt, "select": "max_foil",
                    "candidates": cands, "meta": {"word": w, "shots": shots}})
    return out


# ================================================================= multi-hop geography
CITY_STATE = {  # large non-capital city -> state
    "Dallas": "Texas", "Houston": "Texas", "San Antonio": "Texas", "Los Angeles": "California",
    "San Francisco": "California", "San Diego": "California", "Miami": "Florida", "Orlando": "Florida",
    "Tampa": "Florida", "Chicago": "Illinois", "Seattle": "Washington", "Spokane": "Washington",
    "Detroit": "Michigan", "Philadelphia": "Pennsylvania", "Pittsburgh": "Pennsylvania",
    "Cleveland": "Ohio", "Cincinnati": "Ohio", "Portland": "Oregon", "Baltimore": "Maryland",
    "Milwaukee": "Wisconsin", "Louisville": "Kentucky", "Memphis": "Tennessee",
    "Charlotte": "North Carolina", "Buffalo": "New York", "Rochester": "New York", "Omaha": "Nebraska",
    "Tucson": "Arizona", "Anchorage": "Alaska", "Newark": "New Jersey", "Birmingham": "Alabama",
    "Savannah": "Georgia", "Wichita": "Kansas", "Fargo": "North Dakota", "Billings": "Montana",
    "Charleston": "South Carolina", "Virginia Beach": "Virginia", "Colorado Springs": "Colorado",
    "Fort Worth": "Texas", "Sioux Falls": "South Dakota", "Burlington": "Vermont",
    "Fresno": "California", "Oakland": "California", "El Paso": "Texas", "Jacksonville": "Florida",
    "Toledo": "Ohio", "Knoxville": "Tennessee", "Syracuse": "New York", "Grand Rapids": "Michigan",
    "Eugene": "Oregon", "Tacoma": "Washington", "Scranton": "Pennsylvania", "Peoria": "Illinois",
    "Lexington": "Kentucky", "Greensboro": "North Carolina", "Mobile": "Alabama", "Mesa": "Arizona",
    "Aurora": "Colorado", "Norfolk": "Virginia", "Green Bay": "Wisconsin", "Macon": "Georgia",
}
STATE_CAPITAL = {
    "Texas": "Austin", "California": "Sacramento", "Florida": "Tallahassee", "Illinois": "Springfield",
    "Washington": "Olympia", "Michigan": "Lansing", "Pennsylvania": "Harrisburg", "Ohio": "Columbus",
    "Oregon": "Salem", "Maryland": "Annapolis", "Wisconsin": "Madison", "Kentucky": "Frankfort",
    "Tennessee": "Nashville", "North Carolina": "Raleigh", "New York": "Albany", "Nebraska": "Lincoln",
    "Arizona": "Phoenix", "Alaska": "Juneau", "New Jersey": "Trenton", "Alabama": "Montgomery",
    "Georgia": "Atlanta", "Kansas": "Topeka", "North Dakota": "Bismarck", "Montana": "Helena",
    "South Carolina": "Columbia", "Virginia": "Richmond", "Colorado": "Denver", "South Dakota": "Pierre",
    "Vermont": "Montpelier",
}
CITY_CAPITAL = {c: STATE_CAPITAL[s] for c, s in CITY_STATE.items()}
MULTIHOP = {"state_capital": (CITY_CAPITAL, {
    "containing": lambda c: f"Fact: the capital of the state containing {c} is",
    "located": lambda c: f"The capital of the state where {c} is located is",
    "in_state_whose": lambda c: f"{c} is in the state whose capital is",
    "qa": lambda c: f"Q: What is the capital of the state that {c} is in?\nA:",
    "city_of": lambda c: f"The capital of the state containing {c} is the city of",
})}

# ================================================================= main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/pool_v2.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    fams = {
        "sva": make_sva(rng, {"simple": 600, "across_pp": 1000, "across_rc": 1000}),
        "ioi": make_ioi(rng, 2400),
        "facts": make_relation_family("facts", RELATIONS, rng),
        "antonyms": make_antonyms(rng, 900),
        "multihop": make_relation_family("multihop", MULTIHOP, rng),
    }
    n = 0
    with open(args.out, "w") as f:
        for fam, recs in fams.items():
            for i, r in enumerate(recs):
                r = {"id": f"{fam}_{i:05d}", **r}
                f.write(json.dumps(r) + "\n")
            n += len(recs)
            subs = {}
            for r in recs:
                subs[r["subfamily"]] = subs.get(r["subfamily"], 0) + 1
            print(fam, len(recs), subs)
    print(f"wrote {n} pool prompts to {args.out}")


if __name__ == "__main__":
    main()
