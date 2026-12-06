"""A reproducible offline vector baseline using signed token hashing."""

import hashlib
import re

import numpy as np

DIMENSIONS = 384
STOP = frozenset(
    "a an and are as at be by can did do does for from has have how i in is it label "
    "me of on or s say should tell that the their this to use was what when where "
    "which who will with would you your about according document section report".split()
)


def terms(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP]


def embed(text: str) -> str:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    for word in set(terms(text)):
        digest = hashlib.blake2s(word.encode(), digest_size=4).digest()
        index = int.from_bytes(digest, "little") % DIMENSIONS
        # Use an independent hash bit for the sign so collisions can cancel.
        sign = hashlib.blake2s(word.encode(), digest_size=1, person=b"sign").digest()[0]
        vector[index] += 1 if sign & 1 else -1
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm
    return "[" + ",".join(format(float(value), ".8g") for value in vector) + "]"
