#!/bin/sh
# Startet Alignator mit dem mitgelieferten Python.
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/python/bin/python3" -I -m alignator "$@"
