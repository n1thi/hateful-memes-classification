"""Open SQLite databases with foreign key enforcement."""

from pathlib import Path

from sqlalchemy import URL, create_engine, event
from sqlalchemy.engine import Engine

from src.config import DATABASE_PATH


def create_sqlite_engine(
    database_path: Path = DATABASE_PATH, *, read_only: bool = False
) -> Engine:
    """Create an engine for a local SQLite file."""
    path = database_path.resolve()
    url = (
        URL.create("sqlite", database=path.as_uri(), query={"mode": "ro", "uri": "true"})
        if read_only else URL.create("sqlite", database=str(path))
    )
    engine = create_engine(url, hide_parameters=True)

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys = ON")
        finally:
            cursor.close()

    return engine
