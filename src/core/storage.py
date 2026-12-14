"""Async SQLite persistence layer for lecture sessions, transcripts, insights, and Q&A."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import TracebackType

import aiosqlite

from src.core.models import (
    InsightCard,
    InsightCategory,
    QAMessage,
    SessionInfo,
    SessionState,
    TranscriptSegment,
    utc_now,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    audio_source TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    language TEXT NOT NULL,
    confidence REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transcript_session_time
    ON transcript_segments (session_id, start_sec, created_at);

CREATE TABLE IF NOT EXISTS insight_cards (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    source_quote TEXT,
    start_sec REAL,
    end_sec REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_insights_session_created
    ON insight_cards (session_id, created_at);

CREATE TABLE IF NOT EXISTS qa_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_qa_session_created
    ON qa_messages (session_id, created_at);
"""


class LectureStorage:
    """Async SQLite repository managing lecture study sessions and artifacts."""

    def __init__(self, db_path: Path | str = Path("data/lauscher.db")) -> None:
        self._db_path_str = str(db_path)
        self._db: aiosqlite.Connection | None = None

    async def __aenter__(self) -> LectureStorage:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        """Return the active database connection or raise if uninitialized."""
        if self._db is None:
            raise RuntimeError("LectureStorage is not initialized. Call initialize() first.")
        return self._db

    async def initialize(self) -> None:
        """Open the SQLite connection, enable pragmas, and apply schema migrations."""
        if self._db is not None:
            return

        if self._db_path_str != ":memory:" and not self._db_path_str.startswith("file:"):
            Path(self._db_path_str).parent.mkdir(parents=True, exist_ok=True)

        self._db = await aiosqlite.connect(self._db_path_str)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA foreign_keys = ON;")
        await self._db.execute("PRAGMA journal_mode = WAL;")
        await self._db.executescript(_SCHEMA_SQL)
        await self._db.commit()

    async def close(self) -> None:
        """Close the database connection if open."""
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def create_session(
        self,
        title: str = "Untitled Lecture",
        audio_source: str | None = None,
    ) -> SessionInfo:
        """Create and persist a new lecture listening session."""
        session = SessionInfo(title=title, audio_source=audio_source)
        await self.conn.execute(
            """
            INSERT INTO sessions (id, title, audio_source, started_at, ended_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                session.id,
                session.title,
                session.audio_source,
                session.started_at.isoformat(),
                None,
            ),
        )
        await self.conn.commit()
        return session

    async def get_session(self, session_id: str) -> SessionInfo | None:
        """Fetch a single session by ID."""
        async with self.conn.execute(
            "SELECT id, title, audio_source, started_at, ended_at FROM sessions WHERE id = ?",
            (session_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return self._row_to_session(row) if row is not None else None

    async def list_sessions(self, limit: int = 50) -> list[SessionInfo]:
        """List recent lecture sessions ordered newest first."""
        async with self.conn.execute(
            """
            SELECT id, title, audio_source, started_at, ended_at
            FROM sessions
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (limit,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_session(row) for row in rows]

    async def end_session(self, session_id: str, ended_at: datetime | None = None) -> None:
        """Mark a session as ended."""
        timestamp = (ended_at or utc_now()).isoformat()
        await self.conn.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?",
            (timestamp, session_id),
        )
        await self.conn.commit()

    async def add_transcript_segment(self, segment: TranscriptSegment) -> TranscriptSegment:
        """Persist a transcribed audio segment."""
        await self.conn.execute(
            """
            INSERT INTO transcript_segments (
                id, session_id, text, start_sec, end_sec, language, confidence, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                segment.id,
                segment.session_id,
                segment.text,
                segment.start_sec,
                segment.end_sec,
                segment.language,
                segment.confidence,
                segment.created_at.isoformat(),
            ),
        )
        await self.conn.commit()
        return segment

    async def get_transcript_segments(
        self,
        session_id: str,
        limit: int | None = None,
        since_sec: float | None = None,
    ) -> list[TranscriptSegment]:
        """Retrieve transcript segments for a session in chronological order."""
        query = """
            SELECT id, session_id, text, start_sec, end_sec, language, confidence, created_at
            FROM transcript_segments
            WHERE session_id = ?
        """
        params: list[object] = [session_id]
        if since_sec is not None:
            query += " AND end_sec >= ?"
            params.append(since_sec)

        if limit is not None:
            # Fetch the most recent N rows, then restore ascending chronological order.
            query = f"""
                SELECT * FROM (
                    {query}
                    ORDER BY start_sec DESC, created_at DESC
                    LIMIT ?
                )
                ORDER BY start_sec ASC, created_at ASC
            """
            params.append(limit)
        else:
            query += " ORDER BY start_sec ASC, created_at ASC"

        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_segment(row) for row in rows]

    async def add_insight_card(self, card: InsightCard) -> InsightCard:
        """Persist an extracted lecture insight card."""
        await self.conn.execute(
            """
            INSERT INTO insight_cards (
                id, session_id, category, title, body, source_quote, start_sec, end_sec, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                card.id,
                card.session_id,
                card.category.value,
                card.title,
                card.body,
                card.source_quote,
                card.start_sec,
                card.end_sec,
                card.created_at.isoformat(),
            ),
        )
        await self.conn.commit()
        return card

    async def get_insight_cards(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> list[InsightCard]:
        """Retrieve insight cards for a session ordered oldest-to-newest."""
        query = """
            SELECT id, session_id, category, title, body, source_quote, start_sec, end_sec, created_at
            FROM insight_cards
            WHERE session_id = ?
            ORDER BY created_at ASC
        """
        params: list[object] = [session_id]
        if limit is not None:
            query = f"""
                SELECT * FROM (
                    SELECT id, session_id, category, title, body, source_quote, start_sec, end_sec, created_at
                    FROM insight_cards
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                )
                ORDER BY created_at ASC
            """
            params.append(limit)

        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_insight(row) for row in rows]

    async def add_qa_message(self, message: QAMessage) -> QAMessage:
        """Persist a Q&A message turn."""
        await self.conn.execute(
            """
            INSERT INTO qa_messages (id, session_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                message.id,
                message.session_id,
                message.role,
                message.content,
                message.created_at.isoformat(),
            ),
        )
        await self.conn.commit()
        return message

    async def get_qa_messages(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> list[QAMessage]:
        """Retrieve Q&A messages for a session in chronological order."""
        query = """
            SELECT id, session_id, role, content, created_at
            FROM qa_messages
            WHERE session_id = ?
            ORDER BY created_at ASC
        """
        params: list[object] = [session_id]
        if limit is not None:
            query = """
                SELECT * FROM (
                    SELECT id, session_id, role, content, created_at
                    FROM qa_messages
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                )
                ORDER BY created_at ASC
            """
            params.append(limit)

        async with self.conn.execute(query, params) as cursor:
            rows = await cursor.fetchall()
        return [self._row_to_qa(row) for row in rows]

    async def load_session_state(
        self,
        session_id: str,
        rolling_limit: int = 100,
    ) -> SessionState | None:
        """Reconstruct a SessionState snapshot from stored session records."""
        session = await self.get_session(session_id)
        if session is None:
            return None
        segments = await self.get_transcript_segments(session_id, limit=rolling_limit)
        insights = await self.get_insight_cards(session_id)
        qa_history = await self.get_qa_messages(session_id)
        return SessionState(
            session=session,
            rolling_transcript=segments,
            insights=insights,
            qa_history=qa_history,
        )

    @staticmethod
    def _row_to_session(row: aiosqlite.Row) -> SessionInfo:
        return SessionInfo(
            id=row["id"],
            title=row["title"],
            audio_source=row["audio_source"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
        )

    @staticmethod
    def _row_to_segment(row: aiosqlite.Row) -> TranscriptSegment:
        return TranscriptSegment(
            id=row["id"],
            session_id=row["session_id"],
            text=row["text"],
            start_sec=row["start_sec"],
            end_sec=row["end_sec"],
            language=row["language"],
            confidence=row["confidence"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_insight(row: aiosqlite.Row) -> InsightCard:
        return InsightCard(
            id=row["id"],
            session_id=row["session_id"],
            category=InsightCategory(row["category"]),
            title=row["title"],
            body=row["body"],
            source_quote=row["source_quote"],
            start_sec=row["start_sec"],
            end_sec=row["end_sec"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_qa(row: aiosqlite.Row) -> QAMessage:
        return QAMessage(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
