#!/bin/bash
# Fabrique le film. Se coupe et se relance sans rien perdre : seules les images manquantes sont calculées.
cd "$(dirname "$0")"; set -e
if [ ! -x .venv/bin/python ]; then
  python3.13 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi
.venv/bin/python src/film.py "$@"
