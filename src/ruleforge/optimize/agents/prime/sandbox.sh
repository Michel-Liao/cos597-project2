#!/bin/bash
# Run a command in user, mount and PID namespaces with a root of its own (sandbox_inner.sh): of the host's file systems
# it holds only /usr and /etc, the directories named in SANDBOX_RO (read only) and those in SANDBOX_RW (writable). The
# network is the host's, since the model's endpoint listens on localhost.
# usage: SANDBOX_RO=a:b SANDBOX_RW=c:d SANDBOX_CWD=c sandbox.sh command [args...]
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
exec unshare --user --map-root-user --mount --pid --fork --kill-child -- bash "$here/sandbox_inner.sh" "$@"
