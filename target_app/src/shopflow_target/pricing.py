"""Pure pricing rules (REQ-CHK-002). The seeded `tax_rounding` bug lives here."""

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

TAX_RATE = Decimal("0.08")  # 8 % on the item total, rounded half up
CENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class Quote:
    item_total: Decimal
    tax: Decimal
    total: Decimal


def quote(item_total: Decimal, *, bugs: frozenset[str] = frozenset()) -> Quote:
    # Seeded product bug: truncating instead of rounding. A test checking the total
    # MUST fail with it on, and self-healing must never "fix" that test.
    rounding = ROUND_DOWN if "tax_rounding" in bugs else ROUND_HALF_UP
    item_total = item_total.quantize(CENT)
    tax = (item_total * TAX_RATE).quantize(CENT, rounding=rounding)
    return Quote(item_total=item_total, tax=tax, total=item_total + tax)
