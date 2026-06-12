import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DB_DIR = BASE_DIR / "memory"

# Ensure directories exist
DB_DIR.mkdir(exist_ok=True)
(BASE_DIR / "uploads").mkdir(exist_ok=True)
