#!/usr/bin/env bash
# Starts the STS2 Cockpit web UI with the shared virtual environment of the project (../sts_cockpit_venv, needs torch and numpy).
# Open http://127.0.0.1:8766 once it says it is running. Ctrl+C stops it.
cd "$(dirname "$0")"
../sts_cockpit_venv/bin/python -I ui/server/app.py
