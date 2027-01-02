# ShopFlow web shop: product overview

ShopFlow is a small web shop. A user logs in, browses six products, adds them to a cart,
checks out with a name and postal code, and sees the orders they placed. Every page except
the login page is for logged-in users only.

## Pages

| URL | Heading | Purpose |
| --- | --- | --- |
| /login | Login | Log in with username and password |
| /inventory | Products | Product list, sorting, add to cart / remove from cart |
| /cart | Your cart | Review the cart, remove products, reset the cart, start checkout |
| /checkout | Checkout: your information | First Name, Last Name, Postal Code |
| /checkout/overview | Checkout: overview | Item total, tax, total, Finish |
| /checkout/complete | Checkout: complete | Order confirmation and order number |
| /orders | Your orders | Orders the user has placed, newest first |

Opening `/` goes to `/inventory` when logged in and to `/login` otherwise.

## Users

| Username | State | Behaviour |
| --- | --- | --- |
| standard_user | active | Can log in and shop |
| locked_out_user | locked | Cannot log in; sees "Epic sadface: Sorry, this user has been locked out." |

Both accounts use the environment's demo password, which is configured per environment and
is not written in product documentation.

## Authentication (REQ-AUTH-001 to REQ-AUTH-004)

- The login page has a "Username" field, a "Password" field and a "Login" button.
- A correct login as standard_user lands on the Products page and shows the one-time message
  "Welcome, standard_user! You are logged in."
- A wrong password and an unknown username show the same error: "Epic sadface: Username and
  password do not match any user in this service". The shop never reveals which usernames exist.
- The locked-out message appears only when locked_out_user enters the correct password. With a
  wrong password, locked_out_user sees the generic error above.
- There is no lockout after failed attempts: a locked account is locked by its account state,
  not by a counter.
- The header of every logged-in page has the links "Products", "Cart" and "Orders" and a
  "Log out" button. Logging out returns to the login page with the one-time message
  "You have been logged out."
- Anonymous visitors who open /inventory, /cart, /checkout or /orders are sent to /login.

## Product catalogue (REQ-CAT-001, REQ-CAT-002)

- The Products page lists six products, each with name, description, price and an
  "Add <name> to cart" button.
- Default order: name, A to Z.
- The "Sort by" box offers "Name (A to Z)", "Name (Z to A)", "Price (low to high)" and
  "Price (high to low)", applied with the "Apply sort" button.
- Products with the same price are always listed by name, A to Z. Coffee Mug and Sticker Pack
  both cost $9.99, so Coffee Mug is listed before Sticker Pack in both price orders.

## Related documents

- Checkout: see the checkout notes and the requirements catalogue.
- Cart and orders: see the cart and order history specification.
- Exact on-screen texts: see the UI messages reference.
