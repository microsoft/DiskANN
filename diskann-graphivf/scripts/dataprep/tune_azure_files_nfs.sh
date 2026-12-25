#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Tune Linux NFSv4.1 client parameters for Azure Files Premium SSD shares and
# mount (or remount) the share via AzNFS with nconnect=16.
#
# Usage:
#   sudo ./tune_azure_files_nfs.sh <share_source> <mount_point> [nconnect] [max_session_slots]
#
# Example:
#   sudo ./tune_azure_files_nfs.sh \
#     fs-example.z2.file.storage.azure.net:/fs-example/graphivf-nfs \
#     /mnt/azurefiles 16 1024

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sudo $0 <share_source> <mount_point> [nconnect=16] [max_session_slots=1024]" >&2
    exit 1
fi

SHARE_SOURCE="$1"
MOUNT_POINT="$2"
NCONNECT="${3:-16}"
MAX_SLOTS="${4:-1024}"

if [[ $EUID -ne 0 ]]; then
    echo "Error: must be run as root (sudo)." >&2
    exit 1
fi

# 1. Raise Linux NFSv4.1 client session slot table and enable Azure kernel
#    nconnect read-scaling tunables when present (Ubuntu Azure kernel).
if [[ -w /sys/module/nfs/parameters/max_session_slots ]]; then
    echo "$MAX_SLOTS" > /sys/module/nfs/parameters/max_session_slots
fi
if [[ -w /sys/module/sunrpc/parameters/enable_azure_nconnect ]]; then
    echo Y > /sys/module/sunrpc/parameters/enable_azure_nconnect
fi
if [[ -w /sys/module/sunrpc/parameters/azure_nconnect_readscaling ]]; then
    echo Y > /sys/module/sunrpc/parameters/azure_nconnect_readscaling
fi

# 2. Unmount existing mount cleanly so the kernel creates a fresh nfs_client
#    session with the updated nconnect and max_session_slots values.
if mountpoint -q "$MOUNT_POINT"; then
    if command -v fuser >/dev/null 2>&1 && fuser -m "$MOUNT_POINT" >/dev/null 2>&1; then
        echo "Error: $MOUNT_POINT is busy; stop processes using it before remounting." >&2
        exit 1
    fi
    umount "$MOUNT_POINT"
fi

mkdir -p "$MOUNT_POINT"

# 3. Mount via AzNFS (TLS) with nconnect=16 and noatime.
mount -t aznfs \
    -o "rw,vers=4,minorversion=1,sec=sys,nconnect=${NCONNECT},noatime" \
    "$SHARE_SOURCE" "$MOUNT_POINT"

echo "Mounted $SHARE_SOURCE on $MOUNT_POINT:"
grep -F " $MOUNT_POINT " /proc/mounts
echo "Active xprt connections:"
grep -A 40 "$MOUNT_POINT" /proc/self/mountstats | grep -c "xprt:" || true
