#!/bin/bash
# The inside of sandbox.sh: builds a root of its own on a tmpfs and enters it. Its root holds /usr and /etc (read only),
# /dev, a fresh /proc and /tmp, the read-only directories named in SANDBOX_RO (colon separated) and the writable ones in
# SANDBOX_RW. Runs "$@" from SANDBOX_CWD.
set -euo pipefail

mount --make-rprivate /
root=$(mktemp -d)
mount -t tmpfs -o size=4m tmpfs "$root"

bind() {
    local source=$1 mode=$2
    [ -e "$source" ] || return 0
    if [ -d "$source" ]; then
        mkdir -p "$root$source"
    else
        mkdir -p "$root$(dirname "$source")"
        : > "$root$source"
    fi
    mount --rbind "$source" "$root$source"
    if [ "$mode" = ro ]; then
        mount -o remount,bind,ro "$root$source" 2>/dev/null \
            || mount -o remount,bind,ro,nosuid,nodev "$root$source"
    fi
}

mkdir -p "$root/proc" "$root/tmp" "$root/old"
mount -t proc proc "$root/proc"
mount -t tmpfs -o size=1g tmpfs "$root/tmp"
for path in /usr /etc; do bind "$path" ro; done
bind /dev rw
for link in /bin /sbin /lib /lib64; do
    if [ -L "$link" ]; then ln -s "$(readlink "$link")" "$root$link"; fi
done
IFS=: read -ra read_only <<< "${SANDBOX_RO:-}"
for path in "${read_only[@]}"; do
    if [ -n "$path" ]; then bind "$path" ro; fi
done
IFS=: read -ra writable <<< "${SANDBOX_RW:-}"
for path in "${writable[@]}"; do
    if [ -n "$path" ]; then bind "$path" rw; fi
done

cd "$root"
pivot_root . old
umount -l /old
mount -o remount,ro / 2>/dev/null || true
cd "${SANDBOX_CWD:-/tmp}"
exec "$@"
