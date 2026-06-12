import sqlite3
from pathlib import Path

def get_sqlite_conn(db_path: Path | str) -> sqlite3.Connection:
    """Create and return a configured SQLite connection."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn
