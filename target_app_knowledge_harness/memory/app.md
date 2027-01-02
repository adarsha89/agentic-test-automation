# ShopFlow facts worth knowing up front

- Code: /target_app/src/shopflow_target/. Tests: /target_app/tests/.
- Pages are rendered on the server with Jinja templates. There is no JavaScript.
- `routes.py` handles HTTP, `store.py` owns SQL, `pricing.py` owns tax and totals.
