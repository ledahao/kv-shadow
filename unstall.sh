#!/bin/sh
set -eu
case "$0" in
    */*) exec "${0%/*}/kv-shadow" unstall "$@" ;;
    *) exec ./kv-shadow unstall "$@" ;;
esac
