from decimal import Decimal

import pytest

from shopflow_target.pricing import quote


@pytest.mark.parametrize(
    ("item_total", "tax", "total"),
    [
        ("9.99", "0.80", "10.79"),  # 0.7992 rounds half up
        ("31.98", "2.56", "34.54"),  # REQ-CHK-002 example: 2 x 15.99
        ("0.00", "0.00", "0.00"),
        ("12345.67", "987.65", "13333.32"),
    ],
)
def test_tax_is_8_percent_rounded_half_up(item_total: str, tax: str, total: str) -> None:
    result = quote(Decimal(item_total))
    assert (result.tax, result.total) == (Decimal(tax), Decimal(total))


def test_tax_rounding_bug_truncates() -> None:
    result = quote(Decimal("9.99"), bugs=frozenset({"tax_rounding"}))
    assert (result.tax, result.total) == (Decimal("0.79"), Decimal("10.78"))
