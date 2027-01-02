"""HTML routes. Thin: parse the request, call store/pricing, render a template."""

import time
from collections.abc import Callable, Iterator
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from shopflow_target.config import Settings
from shopflow_target.pricing import quote
from shopflow_target.store import EmptyCart, ProductNotFound, ShopStore, SortOrder
from shopflow_target.templating import TEMPLATES

router = APIRouter()

LOGIN_FAILED = "Epic sadface: Username and password do not match any user in this service"
LOCKED_OUT = "Epic sadface: Sorry, this user has been locked out."  # REQ-AUTH-003
# REQ-AUTH-005: one-time confirmations, shown on the page the redirect lands on (role=status)
LOGIN_SUCCESS = "Welcome, {username}! You are logged in."
LOGGED_OUT = "You have been logged out."
EMPTY_CART = "Error: Your cart is empty"
# REQ-CHK-001: checked in this order, only the first error is shown.
CHECKOUT_FIELDS = (
    ("first_name", "Error: First Name is required"),
    ("last_name", "Error: Last Name is required"),
    ("postal_code", "Error: Postal Code is required"),
)

# Seeded `slow_inventory` bug: longer than the 30 s test timeout. A shorter delay is absorbed
# by Playwright's click, which waits for the navigation it starts (recorded 2026-12-08: 8 s passed).
SLOW_INVENTORY_S = 35.0

ReturnTo = Literal["/inventory", "/cart"]  # allow-list: no open redirect via a form field


def get_store(request: Request) -> Iterator[ShopStore]:
    # One sqlite3 connection per request, never shared between requests. The thread pool may
    # run this setup, the route and the cleanup on different threads (see ShopStore.connect).
    with ShopStore.connect(_settings(request).db_path) as store:
        yield store


def require_user(request: Request) -> str:
    user = request.session.get("user")
    if not isinstance(user, str):
        # Protected pages send anonymous visitors to the login page (REQ-CAT-001).
        raise HTTPException(status.HTTP_303_SEE_OTHER, headers={"Location": "/login"})
    return user


StoreDep = Annotated[ShopStore, Depends(get_store)]
UserDep = Annotated[str, Depends(require_user)]


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _now(request: Request) -> datetime:
    clock: Callable[[], datetime] = request.app.state.clock
    return clock()


def _render(
    request: Request,
    store: ShopStore,
    name: str,
    context: dict[str, Any] | None = None,
    *,
    status_code: int = status.HTTP_200_OK,
) -> HTMLResponse:
    """Every template gets the UI variant, the user, the cart count and the one-time flash
    message (popped: it shows once, on the page after the redirect that set it)."""
    flash = request.session.pop("flash", None)
    user = request.session.get("user")
    cart_count = sum(line.quantity for line in store.cart(user)) if isinstance(user, str) else 0
    if cart_count and "cart_badge_off_by_one" in _settings(request).bugs:
        cart_count += 1  # seeded product bug: the badge disagrees with the cart
    base = {
        "variant": _settings(request).ui_variant,
        "user": user,
        "cart_count": cart_count,
        "flash": flash if isinstance(flash, str) else None,
    }
    return TEMPLATES.TemplateResponse(
        request, name, {**base, **(context or {})}, status_code=status_code
    )


def _see_other(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=status.HTTP_303_SEE_OTHER)  # POST -> GET


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/")
def home(request: Request) -> Response:
    return _see_other("/inventory" if request.session.get("user") else "/login")


# --- auth (REQ-AUTH-001..004) ------------------------------------------------------------
@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, store: StoreDep) -> Response:
    return _render(request, store, "login.html")


@router.post("/login")
def login(
    request: Request,
    store: StoreDep,
    username: Annotated[str, Form()],
    password: Annotated[str, Form()],
) -> Response:
    user = store.authenticate(username, password)  # None for unknown user OR wrong password
    if user is None:
        return _render(
            request,
            store,
            "login.html",
            {"error": LOGIN_FAILED, "username": username},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    if user.locked and "locked_user_can_login" not in _settings(request).bugs:
        return _render(
            request,
            store,
            "login.html",
            {"error": LOCKED_OUT, "username": username},
            status_code=status.HTTP_403_FORBIDDEN,
        )
    request.session.clear()  # new session on login
    request.session["user"] = user.username
    request.session["flash"] = LOGIN_SUCCESS.format(username=user.username)
    return _see_other("/inventory")


@router.post("/logout")
def logout(request: Request) -> Response:
    request.session.clear()
    request.session["flash"] = LOGGED_OUT  # the only thing the new session holds
    return _see_other("/login")


# --- catalogue (REQ-CAT-001..002) --------------------------------------------------------
@router.get("/inventory", response_class=HTMLResponse)
def inventory(
    request: Request, store: StoreDep, user: UserDep, sort: SortOrder = "name_asc"
) -> Response:
    bugs = _settings(request).bugs
    if "slow_inventory" in bugs:
        time.sleep(SLOW_INVENTORY_S)  # sync route: FastAPI runs it in a worker thread
    in_cart = {line.product.sku for line in store.cart(user)}
    shown = sort
    if "sort_price_reversed" in bugs and sort in ("price_asc", "price_desc"):
        shown = "price_desc" if sort == "price_asc" else "price_asc"  # seeded product bug
    return _render(
        request,
        store,
        "products.html",
        {"products": store.products(shown), "sort": sort, "in_cart": in_cart},
    )


# --- cart (REQ-CART-001..004) ------------------------------------------------------------
@router.post("/cart/{sku}/add")
def add_to_cart(store: StoreDep, user: UserDep, sku: str) -> Response:
    try:
        store.add_to_cart(user, sku)
    except ProductNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown product") from None
    return _see_other("/inventory")


@router.post("/cart/{sku}/remove")
def remove_from_cart(
    store: StoreDep,
    user: UserDep,
    sku: str,
    return_to: Annotated[ReturnTo, Form()] = "/inventory",
) -> Response:
    try:
        store.remove_from_cart(user, sku)
    except ProductNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown product") from None
    return _see_other(return_to)


@router.post("/cart/reset")
def reset_cart(store: StoreDep, user: UserDep) -> Response:
    store.reset_cart(user)  # only the user's own cart (REQ-CART-004)
    return _see_other("/cart")


@router.get("/cart", response_class=HTMLResponse)
def cart(request: Request, store: StoreDep, user: UserDep) -> Response:
    return _render(request, store, "cart.html", {"lines": store.cart(user)})


# --- checkout (REQ-CHK-001..003) ---------------------------------------------------------
@router.get("/checkout", response_class=HTMLResponse)
def checkout_page(request: Request, store: StoreDep, user: UserDep) -> Response:
    return _render(request, store, "checkout.html", {"values": {}})


@router.post("/checkout", response_class=HTMLResponse)
def checkout_info(
    request: Request,
    store: StoreDep,
    user: UserDep,
    # Default "": FastAPI treats an empty form value as missing (422). Here an empty or
    # blank field must show the REQ-CHK-001 message instead.
    first_name: Annotated[str, Form()] = "",
    last_name: Annotated[str, Form()] = "",
    postal_code: Annotated[str, Form()] = "",
) -> Response:
    values = {
        "first_name": first_name.strip(),  # trimmed before the required check
        "last_name": last_name.strip(),
        "postal_code": postal_code.strip(),
    }
    error = next((msg for field, msg in CHECKOUT_FIELDS if not values[field]), None)
    if error is None and not store.cart(user):
        error = EMPTY_CART
    if error is not None:
        return _render(
            request,
            store,
            "checkout.html",
            {"values": values, "error": error},
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    request.session["checkout"] = values
    return _see_other("/checkout/overview")


@router.get("/checkout/overview", response_class=HTMLResponse)
def checkout_overview(request: Request, store: StoreDep, user: UserDep) -> Response:
    if "checkout" not in request.session:
        return _see_other("/checkout")
    lines = store.cart(user)
    item_total = sum((line.line_total for line in lines), Decimal("0"))
    price = quote(item_total, bugs=_settings(request).bugs)
    return _render(request, store, "checkout_overview.html", {"lines": lines, "quote": price})


@router.post("/checkout/confirm")
def checkout_confirm(request: Request, store: StoreDep, user: UserDep) -> Response:
    if "checkout" not in request.session:
        return _see_other("/checkout")
    item_total = sum((line.line_total for line in store.cart(user)), Decimal("0"))
    try:
        order = store.place_order(
            user, quote(item_total, bugs=_settings(request).bugs), _now(request)
        )
    except EmptyCart:
        return _render(
            request,
            store,
            "checkout.html",
            {"values": {}, "error": EMPTY_CART},
            status_code=status.HTTP_409_CONFLICT,
        )
    request.session.pop("checkout", None)
    request.session["last_order"] = order.id
    return _see_other("/checkout/complete")


@router.get("/checkout/complete", response_class=HTMLResponse)
def checkout_complete(request: Request, store: StoreDep, user: UserDep) -> Response:
    return _render(
        request, store, "checkout_complete.html", {"order_id": request.session.get("last_order")}
    )


@router.get("/orders", response_class=HTMLResponse)
def orders(request: Request, store: StoreDep, user: UserDep) -> Response:
    return _render(request, store, "orders.html", {"orders": store.orders(user)})
