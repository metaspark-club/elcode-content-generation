from decimal import Decimal

import pytest

from content_gen.agents.c4_checks import price_tokens


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("EGP 450", [("EGP 450", "450", "EGP")]),
        ("450 EGP", [("450 EGP", "450", "EGP")]),
        ("450 LE", [("450 LE", "450", "EGP")]),
        ("From $12.", [("$12", "12", "USD")]),
        ("12.50 USD", [("12.50 USD", "12.50", "USD")]),
        ("Now €1,250.75!", [("€1,250.75", "1250.75", "EUR")]),
        ("CHF 49.90", [("CHF 49.90", "49.90", "CHF")]),
        ("EGP 450 million", [("EGP 450 million", None, "EGP")]),
        ("-$12", [("-$12", "-12", "USD")]),
        ("450 Egyptian pounds", [("450 Egyptian pounds", "450", "EGP")]),
        ("450 US dollars", [("450 US dollars", "450", "USD")]),
        ("12 euros", [("12 euros", "12", "EUR")]),
        ("450 courses", []),
    ],
)
def test_price_tokens(text: str, expected: list[tuple[str, str | None, str]]) -> None:
    """#148 / D-23: C4 and C6 agree on price token boundaries and normalized amounts."""
    assert [(text[p.start : p.end], p.amount, p.currency) for p in price_tokens(text)] == [
        (span, Decimal(amount) if amount is not None else None, currency)
        for span, amount, currency in expected
    ]
