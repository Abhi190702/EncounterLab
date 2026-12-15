"""Exercise the installed CLI with outbound Python socket calls forbidden."""

import runpy
import sys

attempts = []


def audit(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        attempts.append(event)
        raise AssertionError(event)


if __name__ == "__main__":
    sys.addaudithook(audit)
    sys.argv = ["encounterlab", "demo", "--seed", "2027", "--output", *sys.argv[1:]]
    try:
        runpy.run_module("encounterlab", run_name="__main__")
    finally:
        assert not attempts, attempts
        print("No Python outbound socket or DNS attempts")
