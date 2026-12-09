from shopflow_target.security import hash_password, verify_password


def test_correct_password_verifies() -> None:
    assert verify_password("s3cret", hash_password("s3cret"))


def test_wrong_password_is_rejected() -> None:
    assert not verify_password("wrong", hash_password("s3cret"))


def test_same_password_gets_a_new_salt_each_time() -> None:
    assert hash_password("s3cret") != hash_password("s3cret")
