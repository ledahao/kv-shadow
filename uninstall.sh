#!/bin/sh
set -eu
exec "$(dirname "$0")/kv-shadow" uninstall "$@"
