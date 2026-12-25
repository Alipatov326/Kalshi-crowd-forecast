"""Consistent SQLite backup, including committed WAL contents."""

import argparse
import sqlite3
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("database")
p.add_argument("destination")
a = p.parse_args()
if not Path(a.database).is_file():
    raise SystemExit("Source does not exist")
if Path(a.database).resolve() == Path(a.destination).resolve():
    raise SystemExit("Choose a separate destination")
Path(a.destination).parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(a.database) as source, sqlite3.connect(a.destination) as target:
    source.backup(target)
