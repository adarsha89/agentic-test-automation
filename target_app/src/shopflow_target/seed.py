"""Fixed seed data: the same rows on every run (REQ-AUTH-*, REQ-CAT-*)."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class SeedUser:
    username: str
    locked: bool


@dataclass(frozen=True, slots=True)
class SeedProduct:
    sku: str  # stable: used in data-testid and URLs
    name: str
    description: str
    price: Decimal


USERS: tuple[SeedUser, ...] = (
    SeedUser("standard_user", locked=False),
    SeedUser("locked_out_user", locked=True),  # REQ-AUTH-003
    # For test automation: automation_user_01 to automation_user_10, each with its own cart
    *(SeedUser(f"automation_user_{n:02d}", locked=False) for n in range(1, 11)),
)

# Two products share 9.99 on purpose: the price sorts need a name tie-break (REQ-CAT-002).
# 9.99 x 8 % = 0.7992 -> half up 0.80, truncated 0.79 (the tax_rounding bug is visible).
PRODUCTS: tuple[SeedProduct, ...] = (
    SeedProduct("sf-mug", "Coffee Mug", "A 350 ml stoneware mug.", Decimal("9.99")),
    SeedProduct("sf-stickers", "Sticker Pack", "Ten vinyl laptop stickers.", Decimal("9.99")),
    SeedProduct("sf-cap", "Baseball Cap", "Adjustable cotton cap.", Decimal("12.50")),
    SeedProduct("sf-tee", "Classic T-Shirt", "Organic cotton, unisex fit.", Decimal("15.99")),
    SeedProduct("sf-bottle", "Water Bottle", "Insulated steel, 750 ml.", Decimal("24.00")),
    SeedProduct("sf-hoodie", "Zip Hoodie", "Heavyweight fleece hoodie.", Decimal("49.99")),
)
