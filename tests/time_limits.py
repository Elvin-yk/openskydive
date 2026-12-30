"""One limit for every wait that only stops a hanging test.

It is not an expected duration. GitHub's machines sometimes pause for several seconds, so a shorter
limit fails a healthy test. Use a shorter, literal limit only to check speed: when the behaviour under
test would otherwise end by itself, for example through a fallback timeout.
"""

HANG_S = 30
HANG_MS = HANG_S * 1000  # Playwright counts in milliseconds.
# A fixture that holds a thread must outlast the waits that run meanwhile. Otherwise it could release the
# thread by itself and hide a failure.
HOLD_S = 2 * HANG_S
