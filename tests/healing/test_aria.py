from agentic_qa.healing.aria import is_full_page, parse
from tests.data.healing import LOGIN_V2, PRODUCTS_V2
from tests.fakes import LOGIN_PAGE


def test_error_context_nodes_have_roles_names_and_containers() -> None:
    nodes = parse(PRODUCTS_V2)
    cart = next(n for n in nodes if n.name == "Cart 1")
    assert cart.role == "link" and cart.container == ("navigation", "Main")
    button = next(n for n in nodes if n.name == "Remove Coffee Mug from basket")
    assert button.role == "button"
    assert button.container == ("article", "Coffee Mug")  # the nearest named container
    price = next(n for n in nodes if n.text == "$9.99")
    assert price.role == "paragraph"
    assert is_full_page(PRODUCTS_V2)


def test_mcp_snapshots_keep_refs_and_text_values() -> None:
    nodes = parse(LOGIN_PAGE)
    login = next(n for n in nodes if n.role == "button")
    assert (login.name, login.ref) == ("Login", "e10")
    password = next(n for n in parse(LOGIN_V2) if n.name == "Password")
    assert password.text == "e2e-demo-password"


def test_properties_and_escapes() -> None:
    nodes = parse('- main:\n  - textbox "Say \\"hi\\"":\n    - /placeholder: "Find it"\n')
    box = nodes[1]
    assert (box.name, box.placeholder) == ('Say "hi"', "Find it")
    assert not is_full_page('- text: "2"')  # a value-mismatch snapshot is one element
