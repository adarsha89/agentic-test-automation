# Pages, Navigation, Form Fields, Preconditions and States

## Overview

ShopFlow is a small server‑side rendered web shop.  All pages are Jinja templates rendered by the `routes.py` router.  Navigation is provided by the `<header>` in `base.html`.  Form fields are defined in the templates and processed by the corresponding POST routes.  Preconditions (authentication, cart contents, etc.) are enforced in the route handlers.  The application has a handful of *seeded bugs* that can be toggled via the `bugs` setting; they change the normal behaviour of some pages.

---

## Pages

| Page | URL | Template | Preconditions | Notes |
|------|-----|----------|---------------|-------|
| **Login** | `/login` | `login.html` | None (public) | Shows error if login fails. |
| **Inventory / Products** | `/inventory` | `products.html` | User must be logged in (`user` dependency). | Sortable list; add/remove to cart. |
| **Cart** | `/cart` | `cart.html` | User must be logged in. | Shows cart items, allows removal, reset, and link to checkout. |
| **Checkout – Information** | `/checkout` | `checkout.html` | User must be logged in; cart must not be empty. | Collects first name, last name, postal code. |
| **Checkout – Overview** | `/checkout/overview` | `checkout_overview.html` | User must be logged in; session must contain `checkout` data. | Shows cart summary and total. |
| **Checkout – Confirmation** | `/checkout/confirm` (POST) | – | Same as overview. | Places order, clears session checkout data. |
| **Checkout – Complete** | `/checkout/complete` | `checkout_complete.html` | User must be logged in; session must contain `last_order`. | Shows order number. |
| **Orders** | `/orders` | `orders.html` | User must be logged in. | Lists past orders. |
| **Health** | `/health` | – | None | Returns JSON `{"status":"ok"}`. |
| **Home** | `/` | – | None | Redirects to `/inventory` if logged in, otherwise `/login`. |

---

## Navigation

Navigation links are rendered in `base.html` when a user is logged in:

```html
<nav aria-label="Main">
  <a href="/inventory" data-testid="products-link">Products</a>
  <a href="/cart" data-testid="cart-link">Cart{% if cart_count %} <span data-testid="{{ badge_id }}">{{ cart_count }}</span>{% endif %}</a>
  <a href="/orders" data-testid="orders-link">Orders</a>
  <form method="post" action="/logout">
    <button type="submit">Log out</button>
  </form>
</nav>
```

* `badge_id` is `basket-count` in UI‑variant `v2`, otherwise `cart-badge`.  
* The cart link shows a badge with the number of items if `cart_count` is truthy.

The header also contains the brand logo and title.

---

## Form Fields

| Form | Action URL | Method | Fields | Validation / Notes |
|------|------------|--------|--------|--------------------|
| **Login** | `/login` | POST | `username`, `password` | Required; error shown if authentication fails or user is locked. |
| **Add to Cart** | `/cart/<sku>/add` | POST | None | Adds product to cart; redirects to `/inventory`. |
| **Remove from Cart** | `/cart/<sku>/remove` | POST | `return_to` (hidden) | Removes product; redirects to `return_to` (default `/inventory`). |
| **Reset Cart** | `/cart/reset` | POST | None | Clears cart; redirects to `/cart`. |
| **Checkout Information** | `/checkout` | POST | `first_name`, `last_name`, `postal_code` | All required; trimmed; error if any missing or cart empty. |
| **Checkout Confirm** | `/checkout/confirm` | POST | None | Places order; redirects to `/checkout/complete`. |
| **Logout** | `/logout` | POST | None | Clears session; redirects to `/login`. |

All forms use the `novalidate` attribute only on the checkout form to allow server‑side validation.

---

## Preconditions

1. **Authentication**  
   - Routes `/inventory`, `/cart`, `/checkout*`, `/orders` depend on `UserDep`.  
   - If the user is not logged in, the router redirects to `/login`.  
   - The `login` POST route sets `request.session["user"]` on success.

2. **Cart Contents**  
   - `checkout_page` and `checkout_info` require a non‑empty cart; otherwise `EMPTY_CART` error is returned.  
   - `checkout_overview` and `checkout_confirm` check for `request.session["checkout"]` to ensure the user has provided shipping info.

3. **Session Data**  
   - `checkout_confirm` clears `checkout` from the session and stores `last_order`.  
   - `checkout_complete` reads `last_order` to display the order number.

4. **Seeded Bugs**  
   - `bugs` can alter behaviour:  
     * `locked_user_can_login` – allows locked users to log in.  
     * `slow_inventory` – delays inventory rendering.  
     * `sort_price_reversed` – reverses price sorting.  
     * `checkout_overview` – can affect price calculation.  
     * `locked_user_can_login` – see login route.  
   - Bugs are toggled via the request settings (`_settings(request).bugs`).

---

## States

| State | Description | Trigger |
|-------|-------------|---------|
| **Unauthenticated** | No `user` in session. | On app start or after logout. |
| **Authenticated** | `user` present in session. | Successful login. |
| **Cart Empty** | `store.cart(user)` returns empty list. | After reset or new session. |
| **Cart Non‑Empty** | Cart contains at least one line. | After adding an item. |
| **Checkout In‑Progress** | `request.session["checkout"]` set. | After successful checkout info submission. |
| **Order Placed** | `request.session["last_order"]` set. | After checkout confirmation. |
| **Order Completed** | User views `/checkout/complete`. | After redirect from confirm. |

---

## Not Covered

* The `orders.html` template is not shown in the source; its structure is inferred from the route but not documented here.  
* The `checkout_overview.html` template is not present in the repository; its content is not described.  
* Any UI‑variant specific differences beyond the badge ID are not covered.

---