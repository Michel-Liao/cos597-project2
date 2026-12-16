#!/usr/bin/env python3
# Ask the trainer whether it accepts a patch: copied into a Prime Agent session's working directory and run there
# (standard library only). It leaves the patch in requests/ and waits for the trainer's verdict in responses/.
# usage: python check_patch.py [patch.txt]; exit code 0 when the patch is accepted.
import json
import os
import sys
import time
import uuid

WAIT_SECONDS = 120.0


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    path = argv[1] if len(argv) > 1 else os.path.join(here, "patch.txt")
    try:
        with open(path, encoding="utf-8") as handle:
            patch = handle.read()
    except OSError as error:
        print(f"refused: {path} cannot be read ({error})")
        return 1
    name = uuid.uuid4().hex
    requests, responses = os.path.join(here, "requests"), os.path.join(here, "responses")
    os.makedirs(requests, exist_ok=True)
    pending = os.path.join(requests, name + ".tmp")
    with open(pending, "w", encoding="utf-8") as handle:
        handle.write(patch)
    os.replace(pending, os.path.join(requests, name + ".patch"))
    answer = os.path.join(responses, name + ".json")
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if os.path.exists(answer):
            with open(answer, encoding="utf-8") as handle:
                verdict = json.load(handle)
            print(verdict["message"])
            return 0 if verdict["accepted"] else 1
        time.sleep(0.2)
    print(f"refused: the trainer gave no verdict in {WAIT_SECONDS:g} seconds")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
