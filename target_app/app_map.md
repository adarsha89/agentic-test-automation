Page base.html: shared layout
- button "Log out" -> POST /logout
- link "Cart {cart_count}" -> GET /cart
- link "Orders" -> GET /orders
- link "Products" -> GET /inventory
- navigation "Main"

Page cart.html: /cart
- button "Remove {name}" -> POST /cart/{sku}/remove
- button "Reset cart" -> POST /cart/reset
- heading "Your cart"
- link "Checkout" -> GET /checkout
- link "Continue shopping" -> GET /inventory

Page checkout.html: /checkout
- button "Continue" -> POST /checkout
- heading "Checkout: your information"
- link "Cancel" -> GET /cart
- textbox "First Name"
- textbox "Last Name"
- textbox "Postal Code"

Page checkout_complete.html: /checkout/complete
- heading "Checkout: complete"
- heading "Thank you for your order!"
- link "Back Home" -> GET /inventory

Page checkout_overview.html: /checkout/overview
- button "Finish" -> POST /checkout/confirm
- heading "Checkout: overview"
- link "Cancel" -> GET /inventory

Page login.html: /login
- button "Login" -> POST /login
- button "Sign in" -> POST /login
- heading "Login"
- textbox "Password"
- textbox "Username"

Page orders.html: /orders
- heading "Your orders"

Page products.html: /inventory
- article "{name}"
- button "Add {name} to basket" -> POST /cart/{sku}/add
- button "Add {name} to cart" -> POST /cart/{sku}/add
- button "Apply sort" -> GET /inventory
- button "Remove {name} from basket" -> POST /cart/{sku}/remove
- button "Remove {name} from cart" -> POST /cart/{sku}/remove
- combobox "Sort by"
- heading "Products"
- heading "{name}"
- region "Product list"

Journey: Buy a product
1. Log in: button "Login"
2. Open the cart to empty it first: link "Cart {cart_count}"
3. Reset the cart (skip if the button isn't shown: the cart is already empty): button "Reset cart"
4. Go back to the products: link "Continue shopping"
5. Add a product: button "Add {name} to cart"
6. Open the cart: link "Cart {cart_count}"
7. Start checkout: link "Checkout"
8. Enter details: button "Continue"
9. Finish: button "Finish"

Journey: Add a product (max quantity 1 per product: once it is in the cart, it can't be added again, only removed)
1. Open the cart to empty it first: link "Cart {cart_count}"
2. Reset the cart (skip if the button isn't shown: the cart is already empty): button "Reset cart"
3. Go back to the products: link "Continue shopping"
4. Add the product; its button then changes to Remove: button "Add {name} to cart"

Journey: Reset the cart
1. Open the cart: link "Cart {cart_count}"
2. Reset the cart: button "Reset cart"
