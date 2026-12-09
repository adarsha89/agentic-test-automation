# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: sandbox/recording/timing-slow-inventory/sc-1.spec.ts >> SC-1: valid login shows the Products page
- Location: sandbox/recording/timing-slow-inventory/sc-1.spec.ts:3:1

# Error details

```
Test timeout of 30000ms exceeded.
```

# Page snapshot

```yaml
- generic [active] [ref=f1e1]:
  - banner [ref=f1e2]:
    - paragraph [ref=f1e3]:
      - strong [ref=f1e4]: ShopFlow
    - navigation "Main" [ref=f1e5]:
      - link "Products" [ref=f1e6] [cursor=pointer]:
        - /url: /inventory
      - link "Cart" [ref=f1e7] [cursor=pointer]:
        - /url: /cart
      - link "Orders" [ref=f1e8] [cursor=pointer]:
        - /url: /orders
      - button "Log out" [ref=f1e10]
  - main [ref=f1e11]:
    - heading "Products" [level=1] [ref=f1e12]
    - generic [ref=f1e13]:
      - text: Sort by
      - combobox "Sort by" [ref=f1e14]:
        - option "Name (A to Z)" [selected]
        - option "Name (Z to A)"
        - option "Price (low to high)"
        - option "Price (high to low)"
      - button "Apply sort" [ref=f1e15]
    - region "Product list" [ref=f1e16]:
      - article [ref=f1e17]:
        - heading "Baseball Cap" [level=2] [ref=f1e18]
        - paragraph [ref=f1e19]: Adjustable cotton cap.
        - paragraph [ref=f1e20]: $12.50
        - button "Add Baseball Cap to cart" [ref=f1e22]
      - article [ref=f1e23]:
        - heading "Classic T-Shirt" [level=2] [ref=f1e24]
        - paragraph [ref=f1e25]: Organic cotton, unisex fit.
        - paragraph [ref=f1e26]: $15.99
        - button "Add Classic T-Shirt to cart" [ref=f1e28]
      - article [ref=f1e29]:
        - heading "Coffee Mug" [level=2] [ref=f1e30]
        - paragraph [ref=f1e31]: A 350 ml stoneware mug.
        - paragraph [ref=f1e32]: $9.99
        - button "Add Coffee Mug to cart" [ref=f1e34]
      - article [ref=f1e35]:
        - heading "Sticker Pack" [level=2] [ref=f1e36]
        - paragraph [ref=f1e37]: Ten vinyl laptop stickers.
        - paragraph [ref=f1e38]: $9.99
        - button "Add Sticker Pack to cart" [ref=f1e40]
      - article [ref=f1e41]:
        - heading "Water Bottle" [level=2] [ref=f1e42]
        - paragraph [ref=f1e43]: Insulated steel, 750 ml.
        - paragraph [ref=f1e44]: $24.00
        - button "Add Water Bottle to cart" [ref=f1e46]
      - article [ref=f1e47]:
        - heading "Zip Hoodie" [level=2] [ref=f1e48]
        - paragraph [ref=f1e49]: Heavyweight fleece hoodie.
        - paragraph [ref=f1e50]: $49.99
        - button "Add Zip Hoodie to cart" [ref=f1e52]
```