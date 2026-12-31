#!/bin/sh
set -eu
case "$0" in
    */*) exec "${0%/*}/kv-shadow" uninstall "$@" ;;
    *) exec ./kv-shadow uninstall "$@" ;;
esac
