"""Finding system names by the words around them (LDR-0061 step 1). Every system here is made up."""

from __future__ import annotations

import time

import pytest

from cfr_v2.gaps.names import EXAMPLES, SNIPPET, Known, NotSystem, Source, find, prune, tidy

TERMS = [
    NotSystem(t, False, "a made-up list") for t in ["march", "usd", "american", "express", "business", "card", "member"]
]


def src(text: str, document: str = "Holds Procedure", kind: str = "procedures", section: str = "Steps", **kw) -> Source:
    return Source(kind, kw.get("id", document), document, section, "p. 3", text)


def names(*texts: str, known=(), clear_only: bool = False) -> set[str]:
    found = prune(find([src(t, f"Doc {i}") for i, t in enumerate(texts)], known), TERMS)
    return {c.name for c in found.candidates if c.clear or not clear_only}


# Sentences as procedures write them, and the systems each one names. The last ones name none.
LABELLED = [
    ("Log in to Zephyr and search for the account.", {"Zephyr"}),
    ("Sign into the QTRX and open the case.", {"QTRX"}),
    ("The hold is displayed in the HoldView screen.", {"HoldView"}),
    ("Search for the payment in PAYLENS before replying.", {"PAYLENS"}),
    ("Document the call in NoteBridge.", {"NoteBridge"}),
    ("Navigate to Orbit Console and select the customer.", {"Orbit Console"}),
    ("Update the customer's address using mKeeper.", {"mKeeper"}),
    ("Review the letters sent, which are stored in Letter Vault.", {"Letter Vault"}),
    ("Use systems such as DRAKO, Finch and the Tellus Hub to confirm the status.", {"DRAKO", "Finch", "Tellus Hub"}),
    ("The Limit Review Desk (LRD) shows past changes. Check the limit in LRD.", {"LRD"}),
    ("Submit the form via the B2B-Gateway platform.", {"B2B-Gateway"}),
    ("Verify the balance through Kestrel.", {"Kestrel"}),
    ("Note the date in March and tell the customer.", set()),
    ("Review the steps in Section 4 and Table 2.", set()),
    ("Which system was used? Check with your Team Leader.", set()),
    ("Open the letter and review the Card Member request.", set()),
    ("The customer can update the address using the website.", set()),
    ("Enter the amount in USD. Log the call in the notes.", set()),
    ("Look for the account in the list, then go to the next step.", set()),
    ("Source systems feed the report. The source is checked each day.", set()),
]
# Lower case elsewhere in the documents is what tells ordinary words apart.
FILLER = "the hold is placed, the letter is sent and the source of the limit review is noted at the desk. which one is it? a vault, a hub."


def test_it_finds_the_systems_and_little_else():
    found = prune(find([src(t, f"Doc {i}") for i, (t, _) in enumerate(LABELLED)] + [src(FILLER, "Filler")]), TERMS)
    got = {c.name for c in found.candidates}
    wanted = set().union(*(w for _, w in LABELLED))
    missed, wrong = wanted - got, got - wanted
    assert not missed, missed
    assert not wrong, wrong


def test_every_name_comes_with_the_text_it_was_found_in():
    (c,) = find([src("Before you reply. Log in to Zephyr and search for the hold. Then call.")]).candidates
    (example,) = c.examples
    assert example.snippet == "Log in to Zephyr and search for the hold"
    assert (example.use, example.source.document, example.source.where) == ("signed in to", "Holds Procedure", "p. 3")
    assert c.name in example.snippet


def test_a_name_is_clear_when_called_a_system_or_used_in_two_documents():
    once = "Search for the payment in PAYLENS."
    assert names(once) == {"PAYLENS"} and names(once, clear_only=True) == set()
    assert names(once, once, clear_only=True) == {"PAYLENS"}
    assert names("The PAYLENS system is slow.", clear_only=True) == {"PAYLENS"}


def test_every_mention_is_counted_once_by_kind_of_document():
    found = find(
        [
            src("Log in to Orbit Console. Orbit Console is slow. Orbit is not."),
            src("Orbit Console again.", "Second"),
            src("See Orbit Console.", "Article", kind="chc"),
        ]
    )
    (c,) = found.candidates
    assert (c.name, c.mentions, dict(c.documents)) == ("Orbit Console", 4, {"chc": 1, "procedures": 2})
    assert dict(found.documents) == {"procedures": 2, "chc": 1}


def test_spellings_short_names_and_pages_of_a_system_are_one_name():
    found = find(
        [
            src("Log in to Pay-Lens. Log in to PayLens. Log in to PayLens. Search PayLens Home."),
            src("The Limit Review Desk (LRD) is new. Log in to LRD. Open the Limit Review Desk.", "Second"),
        ]
    )
    by_name = {c.name: c for c in found.candidates}
    assert by_name["PayLens"].also == ("Pay-Lens",) or "Pay-Lens" in by_name["PayLens"].also
    assert by_name["LRD"].also == ("Limit Review Desk",) and by_name["LRD"].mentions == 4


def test_a_bracket_that_isnt_a_short_name_joins_nothing():
    assert names("The Limit Review Desk (XYZ) is new. Log in to XYZ.") == {"XYZ"}


def test_known_systems_are_marked_found_without_a_cue_and_listed_when_no_document_names_them():
    known = [Known("Zephyr", "connected", ("ZPH",)), Known("Marlin", "known"), Known("Bison")]
    found = find([src("ZPH shows the hold. Bison does not. Log in to QTRX.")], known)
    assert {c.name: c.known for c in found.candidates} == {"Zephyr": "connected", "Bison": "known", "QTRX": None}
    assert found.unseen == ("Marlin",)


def test_a_name_masked_as_a_persons_is_counted_not_guessed():
    found = find([src("Log in to ⟦PII⟧ and search. The ⟦PII⟧ system is slow. Call ⟦PII⟧.")])
    assert (found.masked, found.candidates) == (2, ())


def test_examples_are_few_short_and_from_different_documents():
    long = "Log in to Zephyr " + "and look at the hold " * 40
    sources = [src(long, f"Doc {i}") for i in range(6)] + [src(long, "Doc 0")]
    (c,) = find(sources).candidates
    assert len(c.examples) == EXAMPLES == len({e.source.document for e in c.examples})
    assert all(len(e.snippet) <= SNIPPET + 4 and "Zephyr" in e.snippet for e in c.examples)


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        ("Orbit Console System", "Orbit Console"),
        ("The Orbit", "Orbit"),
        ("Orbit Step", "Orbit"),
        ("Customer Care Desk", "Customer Care Desk"),
        ("Select Case Desk", "Case Desk"),
        ("Section", None),
        ("Document Vault", "Document Vault"),
        ("X", None),
    ],
)
def test_a_name_loses_the_words_around_it(raw, name):
    assert tidy(raw) == name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Search for the payment in\nPAYLENS today.", {"PAYLENS"}),
        ("Log in to Orbit\nConsole. The Orbit Console is new.", {"Orbit Console"}),
        ("Log in to Zephyr\nReview the account.", {"Zephyr"}),  # the next line's word isn't part of it
        ("| Log in to Zephyr |\n| Orbit |", {"Zephyr"}),
        ("Look up the hold in Step 2 in PAYLENS.", {"PAYLENS"}),
        ("Verify Address in Section 12 in Kestrel", {"Kestrel"}),
        ("Log in to Vision 360. Log in to Vision 720.", {"Vision 360", "Vision 720"}),
        ("Log in to 3DSecure.", {"3DSecure"}),
        ("Log in to \u201cZephyr\u201d now. Open the **Finch** system. Log in to\u00a0Tellus.", {"Zephyr", "Finch", "Tellus"}),
        ("Log in to Orbit/Zephyr.", {"Orbit", "Zephyr"}),
        ("SEARCH IN THE ACCOUNT PROFILE SCREEN\n\nThe account profile is shown.", set()),
        ("LOG IN TO ZEPHYR", {"ZEPHYR"}),
        ("Log in to Zephyr. https://zephyr.example.com/Zephyr/Home or zephyr@example.com", {"Zephyr"}),
        ("Then sign in\nto Zephyr. Please go\nto Finch. Then log in\nto Tellus.", {"Zephyr", "Finch", "Tellus"}),
        ("Use systems such as the DRAKO and Finch.", {"DRAKO", "Finch"}),
        ("The Orbit and Zephyr systems are slow.", {"Orbit", "Zephyr"}),
        ("Log in to Orbit, Finch and Zephyr and select the account.", {"Orbit", "Finch", "Zephyr"}),
        ("Enter the notes in Orbit and the case number in Zephyr.", {"Orbit", "Zephyr"}),
        ("The Finch app is new. Log in to the Finch App.", {"Finch"}),
        ("The Zephyr application shows the hold.", {"Zephyr"}),
        ("Review the Business Card application.", set()),
        ("Open Finch system. Log in to Finch. Review Orbit screen.", {"Finch", "Orbit"}),
        ("Log in to Document Vault. Document Finch screen. The vault is shut.", {"Document Vault", "Finch"}),
        ("LOG IN TO ZEPHYR SELECT THE ACCOUNT", {"ZEPHYR"}),
        ("Use the Orbit Login Screen. Login Password. Sign On Screen.", {"Orbit Login"}),
        ("Login to Orbit. Log in the Finch.", {"Orbit", "Finch"}),
        ("Log in to https://a.example.com. Tellus Group is a vendor.", set()),
        ("Log in to https://a.example.com Tellus Group is a vendor.", set()),
        ("Search PAYLENS for the payment. Check Kestrel too.", {"PAYLENS", "Kestrel"}),
        ("Log in to 'Finch' now. Log in to [Zephyr](https://a.example.com/x) and go.", {"Finch", "Zephyr"}),
        ("Account Overview\nZephyr system shows the hold.", {"Zephyr"}),
        ("**QTRX**  \nFeeder system for mail. The feeder is on.", {"QTRX"}),
        ("Holds\nZephyr and Finch systems show it.", {"Zephyr", "Finch"}),
        ("Log in to ASK. Log in to TAP. The MOVE system is slow. VERIFY Orbit screen.", {"ASK", "TAP", "MOVE", "Orbit"}),
        ("Log in to IT Service Desk.", {"IT Service Desk"}),
        ("Download Orbit screen. Open the Message Hub system. A message to the hub.", {"Orbit", "Message Hub"}),
        ("Log in to Case View. Log in to Fraud Check. A case of fraud.", {"Case View", "Fraud Check"}),
        ("Log in to *Zephyr* and go. Log in to _Finch_.", {"Zephyr", "Finch"}),
        ("Go to Step 12 Zephyr. Open the Section 10 Zephyr screen.", {"Zephyr"}),
        ("Find the hold (see p. 3) in Kestrel. Check the $1.50 fee in PAYLENS.", {"Kestrel", "PAYLENS"}),
        ("Log in to Vision 2. Log in to Vision 3. Log in to Orbit 2 times.", {"Vision 2", "Vision 3", "Orbit"}),
        ("Log in to Zeph\u00adyr. Log in to \u200bFinch. Log in to\u2009Tellus.", {"Zephyr", "Finch", "Tellus"}),
        ("| Verify the hold | Call the customer in Spain |", set()),
        ("Log in to Global Account Risk Review Hub.", {"Global Account Risk Review Hub"}),
        ("Log in to One Two Three Four Five Six Seven Eight Nine Ten Eleven.", set()),
        ("Log in to Café Hub. Log in to Zephyr\u2011Two, then log in to Éclair.", {"Café Hub", "Zephyr-Two", "Éclair"}),
    ],
)  # fmt: skip
def test_names_are_read_as_documents_lay_them_out(text, expected):
    assert names(text) == expected


def test_headings_are_read_once_and_kept_apart_from_the_text():
    parts = [src("Enter your user name.", section="Log in to Zephyr") for _ in range(3)]
    (c,) = find(parts).candidates
    assert (c.name, c.mentions, c.clear) == ("Zephyr", 1, True)


def test_two_documents_with_one_title_are_two():
    same = [src("Search the hold in PAYLENS.", "FAQ", "chc", id=url) for url in ("u1", "u2")]
    (c,) = find(same).candidates
    assert c.clear and c.document_count == 2 and len(c.examples) == 2


def test_a_known_system_keeps_its_uses_whatever_it_is_called():
    known = [
        Known("Orbit", "connected"),
        Known("Limit Desk", "connected"),
        Known("C.A.R.E."),
        Known("Pay_Lens"),
        Known("K2+"),
    ]
    texts = ["Log in to Orbit.", "Log in to Orbit. The orbit is round.", "The Limit Desk (LD) is new. Log in to LD."]
    found = find(
        [src(t, f"D{i}") for i, t in enumerate([*texts, "The C.A.R.E. tool and Pay_Lens and K2+ are here."])], known
    )
    by_name = {c.name: c for c in found.candidates}
    assert by_name["Orbit"].uses == {"signed in to": 2} and by_name["Orbit"].clear
    assert (by_name["Limit Desk"].known, by_name["Limit Desk"].also) == ("connected", ("LD",))
    assert found.unseen == () and "LD" not in by_name


def test_a_systems_pages_join_it_and_another_system_doesnt():
    found = find(
        [src("Log in to Orbit. Open Orbit Home Page. Log in to Orbit Console.")], [Known("Orbit", "connected")]
    )
    by_name = {c.name: c for c in found.candidates}
    assert by_name["Orbit Console"].known is None and by_name["Orbit"].also == (
        "Orbit Home",
    )  # "Page" is never part of a name


def test_one_short_name_for_two_things_is_said_not_merged():
    texts = (
        "The Case Entry System (CES) is new. Log in to CES.",
        "The Client Email Service (CES) is old. Log in to CES.",
    )
    found = find([src(t, f"D{i}") for i, t in enumerate(texts)])
    ces = next(c for c in found.candidates if c.name == "CES")
    assert ces.stands_for == ("Case Entry System", "Client Email Service") and ces.also == ()


def test_a_long_sentence_never_cuts_a_name():
    for words in range(1, 30):
        found = names(f"Search {'the old list ' * words}in Orbit Console today.")
        assert found in ({"Orbit Console"}, set()), (words, found)


def test_a_known_name_is_counted_however_it_is_written():
    known = [Known("Zephyr"), Known("Pay-Lens"), Known("CARE"), Known("Limit Desk"), Known("Foo System")]
    texts = [
        "ZEPHYR is down.",
        "PayLens is slow. Pay Lens too.",
        "Care for the customer.",
        "Log in to the Limit\nDesk today.",
    ]
    found = find([src(t, f"D{i}") for i, t in enumerate([*texts, "The Foo System holds it. Foo is slow."])], known)
    got = {c.name: (c.mentions, dict(c.uses)) for c in found.candidates}
    assert got["Zephyr"][0] == 1 and got["Pay-Lens"][0] == 2 and found.unseen == ("CARE",)
    assert got["Limit Desk"] == (1, {"signed in to": 1})
    assert got["Foo System"] == (2, {"called a system": 1}) and "Foo" not in got


def test_a_defined_system_and_its_name_without_the_word_system_are_one():
    found = find([src("The Case Entry System (CES) is new. Log in to CES. Open Case Entry.")])
    assert [c.name for c in found.candidates] == ["CES"]


def test_one_place_is_one_use_however_many_verbs_lead_to_it():
    (c,) = find([src("Search, review and check the hold in PAYLENS.")]).candidates
    assert c.uses == {"looked in": 1}


def test_a_name_never_runs_over_the_end_of_a_sentence():
    found = find([src("Log in to Orbit Console.", "A"), src("We left Orbit. Console tables are old.", "B")])
    (c,) = [c for c in found.candidates if c.name == "Orbit Console"]
    assert (c.mentions, c.document_count) == (1, 1)


def test_our_own_company_and_the_like_dont_make_a_clear_name():
    found = find([src("Pay using the American Express Website. The website is open.", d) for d in "AB"])
    assert [c.clear for c in found.candidates] == [True]
    assert [c.clear for c in prune(found, TERMS).candidates] == [False]  # kept: "website" isn't listed


def test_a_listed_name_is_kept_apart_with_the_reason():
    text = (
        "Log in to CM. Open the CM Vault screen. Log in to Zephyr. Open the Case Queue system. Open the CM Card screen."
    )
    terms = [NotSystem("cm", False, "people"), NotSystem("card", False, "a product"), NotSystem("Case Queue", True)]
    found = prune(find([src(text)]), terms)
    assert {c.name for c in found.candidates} == {"CM Vault", "Zephyr"}
    out = {o.candidate.name: (o.why, o.check) for o in found.left_out}
    assert out == {
        "CM": ("people", True),
        "CM Card": ("people; a product", False),
        "Case Queue": ("on the list", False),
    }
    assert found.left_out[0].candidate.name == "CM" and found.left_out[0].candidate.examples


def test_the_published_word_lists_are_whole():
    from cfr_v2.gaps import names as module

    grammar = module._listed("snowball-english.txt")
    assert len(grammar) == 174 and {"the", "don't", "cannot"} <= grammar
    assert not {"will", "can", "now", "us"} & grammar  # left out by its authors: they are words of names too
    assert {"open", "go", "hold", "zoom", "swipe"} <= module._listed("microsoft-ui-verbs.txt") <= module._VERBS


def test_a_verb_people_sign_in_to_is_shown_as_left_out():
    (o,) = find([src("Log in to Sync.")]).left_out
    assert o.candidate.name == "Sync" and o.check


def test_card_products_listed_as_applications_are_only_possible():
    assert names("Review Platinum and Gold applications.", clear_only=True) == set()
    assert names("Use applications such as Orbit and Finch.", clear_only=True) == {"Orbit", "Finch"}


def test_a_known_name_is_found_behind_its_short_one():
    found = find([src("The Case Entry System (CES) is new. Log in to CES.")], [Known("Case Entry")])
    (c,) = found.candidates
    assert (c.name, c.known, found.unseen) == ("Case Entry", "known", ())


def test_a_listed_name_goes_however_it_is_shown():
    text = "The Case Queue (CQ) is new. Log in to CQ. Log in to Letter Desk System. Log in to Orbit. Open Orbit Home."
    terms = [NotSystem(t, True) for t in ("Case Queue", "Letter Desk System", "Orbit Home")]
    assert {c.name for c in prune(find([src(text)]), terms).candidates} == {"Orbit"}


def test_another_name_isnt_taken_for_a_short_one():
    found = find([src("The Visa Application (VA) is here. Check Visa. Visa is ok. Log in to VA.")])
    assert {c.name: c.mentions for c in found.candidates}["VA"] == 3  # and never the two of Visa


def test_an_acronym_isnt_counted_with_the_word():
    found = find([src("Log in to CARE. The Care screen is on."), src("Care for them. Care again. care care", "B")])
    (c,) = found.candidates
    assert (c.name, c.mentions, c.document_count) == ("CARE", 1, 1)


def test_a_known_system_is_never_pruned():
    found = prune(find([src("Log in to Business Card.")], [Known("Business Card", "connected")]), TERMS)
    assert [c.name for c in found.candidates] == ["Business Card"] and not found.left_out


def test_an_ordinary_word_the_text_calls_a_system_is_shown_as_left_out():
    found = find([src("Log in to Compass. The compass points north.")])
    (o,) = found.left_out
    assert (o.candidate.name, o.check, found.candidates) == ("Compass", True, ()) and "ordinary word" in o.why


def test_an_alias_that_stands_for_two_things_says_so():
    texts = (
        "The Case Entry System (CES) is new. Log in to CES.",
        "The Client Email Service (CES) is old. Log in to CES.",
    )
    (c, *_) = find([src(t, f"D{i}") for i, t in enumerate(texts)], [Known("Case Entry", aliases=("CES",))]).candidates
    assert c.name == "Case Entry" and c.stands_for == ("Case Entry System", "Client Email Service")


def test_a_plural_is_not_another_thing():
    texts = ("The Case Entry System (CES) is new. Log in to CES.", "Case Entry Systems (CES) hold.")
    (c,) = find([src(t, f"D{i}") for i, t in enumerate(texts)]).candidates
    assert c.name == "CES" and c.stands_for == ()


def test_an_example_always_shows_the_name():
    long = "search for the customer's most recent payment and every single one of the earlier ones that were returned"
    (c,) = find(
        [src(f"{'When you are asked to do so by the customer ' * 4}{long} in Zephyr {'and go on ' * 30}.")]
    ).candidates
    assert "Zephyr" in c.examples[0].snippet and len(c.examples[0].snippet) <= SNIPPET + 4


def test_nothing_to_read_is_nothing_found():
    assert find([]).candidates == ()


def test_ordinary_words_make_a_name_only_as_a_phrase_of_their_own_and_only_possibly():
    text = f"Review the letters in Letter Vault. {FILLER}"
    assert names(text, text, text) == {"Letter Vault"} and names(text, text, text, clear_only=True) == set()
    assert names(text, "a letter vault is a vault for a letter") == set()
    assert names(text, "The Letter Vault tool is new.", clear_only=True) == {"Letter Vault"}


def test_a_large_library_takes_seconds():
    """A tenth of the CHC snapshot's 8,200 articles; a pattern that backtracks would show here."""
    text = (LABELLED[0][0] + " " + FILLER + " Review the Account In Question For Every Such Thing ") * 12
    started = time.perf_counter()
    found = find([src(text, f"A{i}", kind="chc") for i in range(820)])
    assert found.documents["chc"] == 820 and time.perf_counter() - started < 30
