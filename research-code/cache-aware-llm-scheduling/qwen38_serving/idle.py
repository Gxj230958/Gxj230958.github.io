"""Check an npu-smi status snapshot for selected local 910B2C devices."""

import re
import sys


def require_idle(status, cards):
    for card in cards:
        health = re.search(rf"^\|\s*{card}\s+910B2C\s*\|\s*(\w+)", status, re.M)
        idle = re.search(rf"No running processes found in NPU {card}\s*\|", status)
        if not health or health[1] != "OK" or not idle:
            raise RuntimeError(f"NPU {card} is occupied or unhealthy")


if __name__ == "__main__":
    require_idle(sys.stdin.read(), [int(card) for card in sys.argv[1].split(",")])
