"""Checkpoint backend factory."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from harness_demo.errors import ProviderConfigurationError


def _encrypted_serde(encryption_key: SecretStr | None) -> Any | None:
    if encryption_key is None:
        return None
    try:
        from langgraph.checkpoint.serde.encrypted import EncryptedSerializer

        return EncryptedSerializer.from_pycryptodome_aes(
            key=encryption_key.get_secret_value().encode("utf-8")
        )
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ProviderConfigurationError(
            'checkpoint encryption is configured; run: pip install -e ".[encryption]"'
        ) from exc


@asynccontextmanager
async def open_checkpointer(
    database_url: str, *, encryption_key: SecretStr | None = None
) -> AsyncIterator[Any]:
    serde = _encrypted_serde(encryption_key)
    if database_url.startswith("sqlite:///"):
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        configured_path = database_url.removeprefix("sqlite:///")
        if configured_path == ":memory:":
            sqlite_target = configured_path
        else:
            sqlite_path = Path(configured_path).expanduser().resolve()
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            flags = (
                os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            )
            descriptor = os.open(sqlite_path, flags, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
            sqlite_target = str(sqlite_path)
        async with aiosqlite.connect(sqlite_target) as connection:
            saver = AsyncSqliteSaver(connection, serde=serde)
            await saver.conn.execute("PRAGMA busy_timeout=5000")
            if configured_path != ":memory:":
                await saver.conn.execute("PRAGMA journal_mode=WAL")
                await saver.conn.execute("PRAGMA synchronous=FULL")
            await saver.conn.commit()
            yield saver
        return

    if database_url.startswith(("postgresql://", "postgres://")):
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ProviderConfigurationError(
                'PostgreSQL checkpointer is not installed; run: pip install -e ".[postgres]"'
            ) from exc
        async with AsyncPostgresSaver.from_conn_string(database_url, serde=serde) as saver:
            # Idempotent and required by the official checkpointer on first use.
            await saver.setup()
            yield saver
        return

    raise ProviderConfigurationError(f"unsupported database URL: {database_url}")
