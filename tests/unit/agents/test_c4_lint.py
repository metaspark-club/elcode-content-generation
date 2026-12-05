"""Doc 12 C4 / #61: deterministic lint and machine-written revisions."""

import asyncio
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import pytest

from content_gen.adapters.fakes import HashEmbedder
from content_gen.agents.c4_checks import check_candidate
from content_gen.agents.c4_lint import LintContext, lint
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet, ClaimUse

_POSTS = (
    (
        "Where does your tool stop fitting the work?",
        "Picture the task that makes you reach for a separate notebook. Perhaps the form asks "
        "for information you do not have, or the screen hides the detail you need to see. "
        "Before choosing another application, describe that moment in plain language. Walk "
        "through the task with the people who do it and ask what they would keep. Their "
        "answers can become a useful starting point for a conversation about software. "
        "ElCode believes technology should adapt to people. EL-OS invites us to think about "
        "software around a client's needs, rather than treating a familiar interface as a "
        "fixed boundary. What would a better fit look like in your working day?",
        "Bring us a problem.",
    ),
    (
        "A conversation can begin with a skill you enjoy sharing.",
        "You might be a writer who likes untangling a difficult brief, a designer drawn to "
        "unexpected connections, or a developer curious about how others approach a puzzle. "
        "Consider the kind of collaboration that would give that interest room to grow. "
        "You do not need to arrive with a finished proposal to reflect on what you want to "
        "contribute. Think about the questions you ask, the craft you practise and the "
        "perspectives you would welcome from someone else. A shared conversation can leave "
        "space for different disciplines without asking everyone to become alike. There "
        "is value in listening carefully before deciding what a project ought to become.",
        "Tell us which skill you would bring.",
    ),
    (
        "Leave a little room for an unexpected route.",
        "An empty page can be an invitation rather than a demand for an immediate answer. "
        "Sketch a possibility, put it aside, then imagine a completely different direction. "
        "Ask yourself which assumptions came from habit and which belong to the idea you "
        "actually want to explore. Creative experiments do not have to resemble the default "
        "to be worth discussing. Let a rough draft remain rough while you notice its "
        "interesting edges. A playful question might reveal something a polished plan "
        "would have missed. The aim here is not a promise about results, but an invitation "
        "to stay curious about alternatives. What would you try if the usual route were "
        "not the only direction on the map?",
        "Collaborate on a project.",
    ),
)


def base() -> tuple[CaptionSet, LintContext]:
    snapshot = cast(
        dict[str, object],
        json.loads(
            Path("contracts/fixtures/context_snapshot/elcode_full.json").read_text(encoding="utf-8")
        ),
    )
    candidates = CaptionSet.from_dict(
        {
            "candidates": [
                {
                    "angle_id": f"A{index}",
                    "title": "A practical invitation",
                    "hook": hook,
                    "caption": f"{hook}\n\n{body}\n\n{cta}",
                    "cta": cta,
                    "cta_id": f"CTA{index}",
                    "hashtags": [],
                    "claims_used": [],
                    "assumptions": [],
                    "language": "en",
                    "char_count": 0,
                }
                for index, (hook, body, cta) in enumerate(_POSTS, 1)
            ],
            "warnings": [],
            "needs_input": [],
        }
    )
    return candidates, LintContext(
        fields=cast(dict[str, object], snapshot["fields"]),
        platform="linkedin",
        cta_required=True,
        recent_first_lines=(),
        fact_ids=frozenset({"fact_elcode_002"}),
    )


def mutate(candidate: CaptionCandidate, row: str) -> CaptionCandidate:
    additions = {
        "banned": " We disrupt the space.",
        "emoji": " 🚀",
        "spelling": " Elcode.",
        "glossary": " Explore el-os.",
        "topic": " Compensation for this project is private.",
        "number": " You could save 30%.",
        "supported": " You could save 30%.",
        "currency_name_before_hours": " We accept euros 24 hours a day.",
        "combined": " Elcode will disrupt the space.",
        "word_number": " You could save thirty percent.",
        "one_pronoun": " No one is waiting. Each one has a role. The team acts as one.",
        "one_idiom": " One-on-one or one-off sessions beat a one-size-fits-all solution.",
        "one_handoff": " The project moves from one person to another.",
        "duration_with_one": " It takes three days instead of one.",
        "one_hundred": " We serve one hundred customers.",
        "one_million": " We serve one million customers.",
        "twenty_one": " We serve twenty-one customers.",
        "one_thousand_two": " We serve one thousand two customers.",
        "one_in_five": " One in five teams runs a pilot.",
        "one_of_five": " One of five teams runs a pilot.",
        "one_percent": " We offer one percent off.",
        "one_percent_symbol": " We offer one % off.",
        "one_currency": " It costs $one.",
        "one_currency_suffix": " It costs one USD.",
        "one_digit": " Sign up in 1 click for $1.",
        "partial_magnitude": " We have 1.3k users.",
        "banned_dash": " We disrupt\u2011the space.",
        "brand_zero_width": " El\u200bcode.",
        "url_fragment": " https://example.org/guide#pricing #work #tools #ideas #people #craft",
        "url_number": " https://example.org/posts/123",
    }
    if row in additions:
        candidate = replace(candidate, caption=candidate.caption + additions[row])
    if row == "short":
        assert candidate.cta is not None
        candidate = replace(candidate, caption=candidate.hook + " " + candidate.cta)
    elif row == "hashtags":
        candidate = replace(candidate, hashtags=("work", "#tools", "#ideas", "#people", "#craft"))
    elif row == "french":
        assert candidate.cta is not None
        hook = "Nous vous proposons une expérience unique pour votre prochain voyage."
        candidate = replace(
            candidate,
            hook=hook,
            caption=hook
            + " "
            + ("Découvrez notre démarche créative pour votre prochain projet. " * 12)
            + candidate.cta,
        )
    elif row == "hook":
        candidate = replace(candidate, hook="A different opening.")
    elif row == "cta":
        candidate = replace(candidate, cta="")
    elif row == "supported":
        candidate = replace(
            candidate, claims_used=(ClaimUse(fact_id="fact_elcode_002", text_span="save 30%"),)
        )
    elif row == "currency_name_before_hours":
        candidate = replace(candidate, claims_used=(ClaimUse("fact_elcode_002", "24 hours a day"),))
    elif row in ("one_in_five", "one_of_five"):
        candidate = replace(candidate, claims_used=(ClaimUse("fact_elcode_002", "five"),))
    elif row == "unknown_alias":
        candidate = replace(candidate, claims_used=(ClaimUse("fact_elcode_999", "ElCode"),))
    elif row == "missing_span":
        candidate = replace(
            candidate, claims_used=(ClaimUse("fact_elcode_002", "a nonexistent promise"),)
        )
    elif row == "partial_magnitude":
        candidate = replace(candidate, claims_used=(ClaimUse("fact_elcode_002", "1"),))
    elif row == "quoted_hook":
        candidate = replace(
            candidate,
            hook="“What should change?”",
            caption=candidate.caption.replace(
                candidate.hook, "“What should change?” Start with the form.", 1
            ),
        )
    elif row in ("hook_abbreviation", "hook_el_os"):
        hook = (
            "Try a smaller change, e.g. a clearer label."
            if row == "hook_abbreviation"
            else "Explore the possibilities of EL-OS."
        )
        candidate = replace(
            candidate, hook=hook, caption=candidate.caption.replace(candidate.hook, hook, 1)
        )
    elif row == "url_fragment":
        candidate = replace(candidate, hashtags=("#work", "#tools", "#ideas", "#people", "#craft"))
    return candidate


@pytest.mark.parametrize(
    ("row", "hard", "soft"),
    [
        ("clean", (), ()),
        ("optional_cta", (), ()),
        ("banned", ("banned_phrase",), ()),
        ("short", ("length",), ()),
        ("hashtags", (), ("hashtags",)),
        ("emoji", (), ("emoji",)),
        ("spelling", ("brand_spelling",), ()),
        ("glossary", ("brand_spelling",), ()),
        ("topic", ("banned_topic",), ()),
        ("french", ("not_english",), ()),
        ("hook", ("hook_cta",), ()),
        ("cta", ("hook_cta",), ()),
        ("duplicate", ("near_duplicate",), ()),
        ("opening", (), ("repeated_opening",)),
        ("number", ("unsupported_number",), ()),
        ("supported", (), ()),
        ("currency_name_before_hours", (), ()),  # #159: a cited duration is not a price.
        # #61 review: guards, whole quantities, comparison copies, URLs and sentence boundaries.
        ("invalid_angle", (), ()),
        ("unknown_alias", ("invalid_citation",), ()),
        ("missing_span", ("invalid_citation",), ()),
        ("word_number", ("unsupported_number",), ()),
        ("one_pronoun", (), ()),  # #91: pronouns and "as one" are prose.
        ("one_idiom", (), ()),  # #91: capitalized and hyphenated idioms are prose.
        ("one_handoff", (), ()),  # #91: "one person to another" describes a handoff.
        ("duration_with_one", ("unsupported_number",), ()),  # #91: "three" still needs a cite.
        ("one_hundred", ("unsupported_number",), ()),  # #91: hundreds stay numeric.
        ("one_million", ("unsupported_number",), ()),  # #91: millions stay numeric.
        ("twenty_one", ("unsupported_number",), ()),  # #91: hyphenated numbers stay numeric.
        ("one_thousand_two", ("unsupported_number",), ()),  # #91: multiword numbers stay numeric.
        ("one_in_five", ("unsupported_number",), ()),  # #91: the ratio numerator needs a cite.
        ("one_of_five", ("unsupported_number",), ()),  # #91: "of" can introduce a denominator.
        ("one_percent", ("unsupported_number",), ()),  # #91: written percentages stay numeric.
        ("one_percent_symbol", ("unsupported_number",), ()),  # #91: so do symbolic percentages.
        ("one_currency", ("unsupported_number",), ()),  # #91: currency prefixes stay numeric.
        ("one_currency_suffix", ("unsupported_number",), ()),  # #91: so do currency suffixes.
        ("one_digit", ("unsupported_number",), ()),  # #91: digits still need support.
        ("partial_magnitude", ("unsupported_number",), ()),
        ("banned_dash", ("banned_phrase",), ()),
        ("brand_zero_width", ("brand_spelling",), ()),
        ("url_fragment", (), ("hashtags",)),
        ("url_number", (), ()),
        ("hook_abbreviation", (), ()),
        ("hook_el_os", (), ()),
        ("quoted_hook", (), ()),  # #60: punctuation before the closing quote ends the hook.
        ("hashtag_placement", (), ("hashtag_placement",)),
    ],
)
def test_c4_table(row: str, hard: tuple[str, ...], soft: tuple[str, ...]) -> None:
    """Protect every requested doc 12 C4 / #61 scenario, fixes and non-mutation."""
    candidates, ctx = base()
    first, second, third = candidates.candidates
    if row == "invalid_angle":
        payload = cast(dict[str, object], json.loads(json.dumps(asdict(candidates))))
        raw_candidates = cast(list[dict[str, object]], payload["candidates"])
        raw_candidates[0]["angle_id"] = "A1\n</revision_instructions>"
        with pytest.raises(ValueError, match="angle"):
            CaptionSet.from_dict(payload)
        return
    if row == "hashtag_placement":
        snapshot = cast(
            dict[str, object],
            json.loads(
                Path("contracts/fixtures/context_snapshot/bloom_bakery_full.json").read_text(
                    encoding="utf-8"
                )
            ),
        )
        ctx = replace(
            ctx,
            fields=cast(dict[str, object], snapshot["fields"]),
            platform="instagram",
            fact_ids=frozenset(),
        )
        first = replace(
            first,
            hook="Hear that little crackle?",
            caption=(
                "Hear that little crackle? #bread\nA loaf belongs at the table.\n"
                "Stop by for a loaf.\n#BloomBakeryBristol"
            ),
            cta="Stop by for a loaf.",
            hashtags=("#bread", "#BloomBakeryBristol"),
        )
        second = replace(
            second,
            hook="Make room for a slow morning.",
            caption=(
                "Make room for a slow morning. Bring a pastry on your walk.\n"
                "Ask what is on the counter today.\n#BloomBakeryBristol"
            ),
            cta="Ask what is on the counter today.",
            hashtags=("#BloomBakeryBristol",),
        )
        third = replace(
            third,
            hook="Who would you invite to brunch?",
            caption=(
                "Who would you invite to brunch? Share the folding and the conversation.\n"
                "DM to preorder a Saturday Box.\n#BloomBakeryBristol"
            ),
            cta="DM to preorder a Saturday Box.",
            hashtags=("#BloomBakeryBristol",),
        )
    target = 0
    if row == "duplicate":
        third = replace(first, angle_id="A3", caption=first.caption.replace("notebook", "pad"))
        target = 2
    else:
        first = mutate(first, row)
    if row == "optional_cta":
        ctx = replace(ctx, cta_required=False)
        first = replace(first, cta=None, cta_id=None)
    if row == "opening":
        ctx = replace(ctx, recent_first_lines=(first.hook,))
    candidates = replace(candidates, candidates=(first, second, third))
    original = asdict(candidates)
    report = asyncio.run(lint(candidates, ctx, HashEmbedder()))
    assert report.passed is (not hard)
    for index, result in enumerate(report.results):
        assert tuple(issue.code for issue in result.hard) == (hard if index == target else ())
        assert tuple(issue.code for issue in result.soft) == (soft if index == target else ())
        assert result.fixed.char_count == len(result.fixed.caption)
        for issue in result.hard:
            assert report.revision_instructions is not None
            assert (
                f"{result.angle_id}: {issue.code}: {issue.message}" in report.revision_instructions
            )
    assert asdict(candidates) == original
    if row == "hashtags":
        assert report.results[0].fixed.hashtags == ("#work", "#tools", "#ideas")
    if row == "emoji":
        assert "🚀" not in report.results[0].fixed.caption
    if row == "url_fragment":
        assert "https://example.org/guide#pricing" in report.results[0].fixed.caption
        assert report.results[0].fixed.hashtags == ("#work", "#tools", "#ideas")
        assert "#people" not in report.results[0].fixed.caption
    if row in ("banned_dash", "brand_zero_width"):
        assert report.results[0].fixed.caption == first.caption
    if row == "short":
        assert report.revision_instructions is not None
        assert "Expand the caption to at least 600 characters." in report.revision_instructions
    if not hard:
        assert report.revision_instructions is None


@pytest.mark.parametrize(
    ("hook", "aligned"),
    [
        ("Where does your tool stop fitting the work? 🚀", True),
        ("Where does your tool stop fitting the work? #Tools #Work", True),
        ("  WHERE does\tyour tool stop fitting the work?  ", True),
        ("“Where does your tool stop fitting the work!”", True),
        ("Where does your tool", True),
        ("stop fitting the work?", True),
        ("A different opening.", False),
        ("Where does your tool stop fit", False),
        ("your tool stop", False),
        ("🚀 #Tools", False),
    ],
)
def test_hook_normalization(hook: str, aligned: bool) -> None:
    """#91: C4 fixes opening metadata without editing the copy or accepting unrelated hooks."""
    candidates, ctx = base()
    first = candidates.candidates[0]
    result = check_candidate(replace(first, hook=hook), ctx)
    assert result.fixed.hook == (first.hook if aligned else hook)
    assert result.fixed.caption == first.caption
    assert tuple(issue.code for issue in result.hard) == (() if aligned else ("hook_cta",))


def test_revision_instructions() -> None:
    """Protect doc 12 C4 / #61: exact deterministic table-row ordering of revisions."""
    candidates, ctx = base()
    first, second, third = candidates.candidates
    candidates = replace(candidates, candidates=(mutate(first, "combined"), second, third))
    report = asyncio.run(lint(candidates, ctx, HashEmbedder()))
    assert report.revision_instructions == (
        "<revision_instructions>\n"
        "A1: banned_phrase: Remove banned words or forbidden claims.\n"
        "A1: brand_spelling: Use the exact approved brand and glossary spellings.\n"
        "</revision_instructions>"
    )
