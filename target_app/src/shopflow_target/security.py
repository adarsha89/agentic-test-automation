"""Password hashing with stdlib scrypt (no extra dependency)."""

import hashlib
import hmac
import os

_N, _R, _P = 2**14, 8, 1  # scrypt cost parameters (fine for a local test app)


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=_N, r=_R, p=_P)
    return hmac.compare_digest(candidate.hex(), digest_hex)  # constant-time compare
