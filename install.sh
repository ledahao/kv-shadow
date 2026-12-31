#!/bin/sh
set -eu
case "$0" in
    */*) exec "${0%/*}/kv-shadow" install "$@" ;;
    *) exec ./kv-shadow install "$@" ;;
esac
