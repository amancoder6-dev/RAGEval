from __future__ import annotations

import json
from pathlib import Path


def entry(question_id: str, category: str, question: str, answer: str, path: str, section: str, evidence: str, answerable: bool = True) -> dict:
    return {
        "question_id": question_id,
        "category": category,
        "question": question,
        "ground_truth_answer": answer,
        "expected_doc_path": path,
        "expected_section": section,
        "expected_evidence_span": evidence,
        "is_answerable": answerable,
    }


factual = [
    ("What are the two core purposes of the United Nations stated in the Preamble?", "The Charter seeks to save succeeding generations from war and reaffirm faith in fundamental human rights, dignity, equal rights, justice, and social progress.", "un-charter.md", "Preamble", "save succeeding generations"),
    ("What principle makes all United Nations Members sovereign equals?", "Article 2 establishes the sovereign equality of all United Nations Members.", "un-charter.md", "Article 2", "sovereign equality"),
    ("How must members settle international disputes under the UN Charter?", "Members must settle disputes by peaceful means in a way that does not endanger international peace, security, or justice.", "un-charter.md", "Article 2", "peaceful means"),
    ("What responsibility does the Security Council have under Article 24?", "Article 24 gives the Security Council primary responsibility for the maintenance of international peace and security.", "un-charter.md", "Article 24", "primary responsibility"),
    ("How many total members does the Security Council have?", "The Security Council has fifteen members.", "un-charter.md", "Article 23", "fifteen Members"),
    ("How are decisions on procedural matters in the Security Council made?", "Procedural decisions require an affirmative vote of nine members.", "un-charter.md", "Article 27", "procedural matters"),
    ("What are the five permanent members of the Security Council?", "The permanent members are China, France, Russia, the United Kingdom, and the United States.", "un-charter.md", "Article 23", "permanent members"),
    ("What is the WTO's role in international trade?", "The WTO is the international organization dealing with the rules of trade between nations.", "wto-principles.md", "Understanding the WTO", "rules of trade"),
    ("What does WTO most-favored-nation treatment require?", "It requires treating trading partners equally, generally avoiding discrimination between like imported products from different members.", "wto-principles.md", "Most-favoured nation", "non-discrimination"),
    ("What is the WTO national treatment principle?", "Imported and locally produced goods and services must generally receive equal competitive treatment under national treatment.", "wto-principles.md", "National treatment", "equal treatment"),
    ("What are the three basic principles of UN peacekeeping?", "UN peacekeeping is based on consent of the parties, impartiality, and non-use of force except in self-defense or defense of the mandate.", "un-peacekeeping-principles.md", "Principles", "consent"),
    ("Who authorizes United Nations peacekeeping missions?", "The UN Security Council authorizes peacekeeping operations.", "un-peacekeeping-mandates.md", "Mandates", "Security Council"),
    ("What can a permanent member cast to prevent a substantive Security Council resolution?", "A permanent member can cast a veto.", "un-charter.md", "Article 27", "affirmative vote"),
    ("How much is one General Assembly vote worth per member?", "Each member of the General Assembly has one vote.", "un-charter.md", "Article 18", "one vote"),
    ("What can the Vienna Convention treaties govern?", "The Vienna Convention governs treaties between states, including their conclusion, entry into force, interpretation, amendment, termination, and invalidity.", "vienna-convention-law-of-treaties.md", "Vienna Convention", "treaties"),
    ("What is the function of the International Court of Justice?", "The ICJ settles legal disputes between states and gives advisory opinions on legal questions referred by authorized UN bodies.", "international-court-of-justice.md", "Statute", "legal disputes"),
    ("What do African Union objectives include?", "The African Union promotes unity, solidarity, sovereignty, territorial integrity, and sustainable development among African states.", "african-union-overview.md", "Overview", "territorial integrity"),
    ("What does the African Union aim to promote?", "The African Union promotes unity, solidarity, sovereignty, territorial integrity, and sustainable development among African states.", "african-union-overview.md", "Overview", "unity"),
    ("What is the International Criminal Court intended to prosecute?", "The ICC prosecutes genocide, crimes against humanity, war crimes, and the crime of aggression.", "international-criminal-court.md", "Jurisdiction", "genocide"),
    ("Which legal instruments protect civilians and persons in armed conflict?", "The Geneva Conventions and their Additional Protocols establish protections for civilians and people no longer participating in hostilities.", "geneva-conventions.md", "Geneva Conventions", "civilian"),
]

exact = [
    ("What UN Charter article states that members refrain from force against territorial integrity or political independence?", "Article 2(4)", "un-charter.md", "Article 2", "Article 2"),
    ("Name the WTO principle requiring equal treatment of trading partners.", "Most-favored-nation treatment", "wto-principles.md", "Most-favoured nation", "Most-favoured nation"),
    ("Name the WTO principle comparing imported and domestic goods.", "National treatment", "wto-principles.md", "National treatment", "National treatment"),
    ("Name the three principles of UN peacekeeping.", "Consent, impartiality, and non-use of force except in self-defense or defense of the mandate", "un-peacekeeping-principles.md", "Principles", "impartiality"),
    ("Which UN organ authorizes a peacekeeping mandate?", "Security Council", "un-peacekeeping-mandates.md", "Mandates", "Security Council"),
    ("What UN term describes a permanent member blocking a substantive resolution?", "Veto", "un-charter.md", "Article 27", "permanent members"),
    ("How many votes does each UN General Assembly member receive?", "One", "un-charter.md", "Article 18", "one vote"),
    ("Which convention is the primary treaty on treaties?", "Vienna Convention on the Law of Treaties", "vienna-convention-law-of-treaties.md", "Vienna Convention", "Vienna Convention"),
    ("Name the UN court that settles disputes between states.", "International Court of Justice", "international-court-of-justice.md", "Statute", "International Court of Justice"),
    ("Name the continental organization promoting African unity.", "African Union", "african-union-overview.md", "Overview", "African Union"),
    ("Name the ICC crime involving widespread or systematic attacks against civilians.", "Crime against humanity", "international-criminal-court.md", "Jurisdiction", "crimes against humanity"),
    ("Name the humanitarian legal framework for armed conflict protection.", "Geneva Conventions", "geneva-conventions.md", "Geneva Conventions", "Geneva Conventions"),
    ("What UN Charter principle concerns the domestic jurisdiction of states?", "Domestic jurisdiction", "un-charter.md", "Article 2", "domestic jurisdiction"),
    ("What two-thirds threshold is used for important General Assembly decisions?", "Two-thirds majority", "un-charter.md", "Article 18", "two-thirds"),
    ("Name the African continental organization promoting unity and development.", "African Union", "african-union-overview.md", "Overview", "African Union"),
]

synthesis = [
    ("How do UN Charter Articles 2 and 24 interact in maintaining peace?", "Article 2 requires peaceful settlement and prohibits force inconsistent with UN purposes, while Article 24 gives the Security Council primary responsibility for international peace and security.", "un-charter.md", "Articles 2 and 24", "primary responsibility"),
    ("How do WTO most-favored-nation and national treatment principles reinforce non-discrimination?", "Most-favored-nation treatment requires equal treatment among trading partners, and national treatment requires equal competitive conditions for imported and domestic products.", "wto-principles.md", "Trade principles", "non-discrimination"),
    ("Why does a UN peacekeeping mandate still require consent, impartiality, and limited force?", "Peacekeeping relies on host-party consent and impartial implementation, while force is restricted to self-defense or defense of the mandate.", "un-peacekeeping-principles.md", "Principles", "non-use of force"),
    ("How do Security Council authorization and veto affect peacekeeping mandates?", "The Security Council authorizes and frames mandates, but substantive action can be blocked when a permanent member exercises a veto.", "un-peacekeeping-mandates.md", "Mandates", "veto"),
    ("How do sovereign equality and domestic jurisdiction limit UN intervention?", "Sovereign equality and domestic jurisdiction protect states from intervention in internal matters, subject to charter-authorized enforcement measures.", "un-charter.md", "Article 2", "domestic jurisdiction"),
    ("How do treaty law and state consent relate in international relations?", "Treaty law regulates the conclusion and obligations of agreements, while only competent states and their consent create or change treaty commitments.", "vienna-convention-law-of-treaties.md", "Vienna Convention", "consent"),
    ("How do the ICJ and Geneva Conventions support international law in conflict?", "The ICJ resolves legal disputes and gives opinions under international law, while the Geneva Conventions establish humanitarian rules for armed conflict.", "international-court-of-justice.md", "Statute", "legal disputes"),
    ("How do African Union and WTO goals relate to regional and global cooperation?", "The African Union promotes regional unity and development, while the WTO provides nondiscriminatory multilateral rules for international trade.", "african-union-overview.md", "Overview", "development"),
    ("How do African Union and UN principles relate to sovereignty?", "Both emphasize sovereign equality or territorial integrity, while recognizing collective action mechanisms for peace and regional or global governance.", "african-union-overview.md", "Overview", "sovereignty"),
    ("How do ICC jurisdiction and the Geneva Conventions address accountability in armed conflict?", "The Geneva Conventions define humanitarian protections and violations, while the ICC may prosecute genocide, crimes against humanity, and war crimes within its jurisdiction.", "international-criminal-court.md", "Jurisdiction", "war crimes"),
]

unanswerable = [
    ("How many stars are in the flag of the United Nations?", "UN flag star count"),
    ("What is the capital of every African Union member state?", "African capitals"),
    ("What private bank issued the WTO's founding charter?", "WTO bank"),
    ("What is the exact future date of the next Hague Peace Conference?", "future peace conference"),
    ("What secret veto code does the Security Council use?", "secret veto code"),
]

rows: list[dict] = []
for index, item in enumerate(factual, 1):
    rows.append(entry(f"Q{index:02}", "single_hop_factual", *item))
for offset, item in enumerate(exact, 21):
    question, answer, path, section, evidence = item
    rows.append(entry(f"Q{offset:02}", "exact_identifier", question, answer, path, section, evidence))
for offset, item in enumerate(synthesis, 36):
    question, answer, path, section, evidence = item
    rows.append(entry(f"Q{offset:02}", "multi_section_synthesis", question, answer, path, section, evidence))
for offset, item in enumerate(unanswerable, 46):
    question, evidence = item
    rows.append(entry(f"Q{offset:02}", "out_of_scope", question, "INSUFFICIENT_CONTEXT", "not-in-corpus.md", "None", evidence, False))

output = Path(__file__).resolve().parents[1] / "eval" / "ground_truth.jsonl"
output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} geopolitical ground-truth entries")
