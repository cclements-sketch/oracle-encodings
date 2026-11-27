#!/usr/bin/env python3
"""ssh's SSH_ASKPASS helper for the dashboard: answers ONE kind of question, the key passphrase.

server.py points SSH_ASKPASS at a tiny wrapper (local/askpass.cmd or local/askpass.sh) that runs this
file.  ssh calls it with the prompt as its argument and reads the answer from stdout.  The passphrase
is handed over in the environment of that one ssh process (MAZE_DASH_PASSPHRASE); it is never written
to disk.  Any other prompt (a password, a host-key question) gets no answer, so the passphrase can
never be sent to a server by mistake.
"""
import os
import sys

prompt = " ".join(sys.argv[1:]).lower()
if "passphrase" not in prompt:
    sys.exit(1)
sys.stdout.write(os.environ.get("MAZE_DASH_PASSPHRASE", "") + "\n")
