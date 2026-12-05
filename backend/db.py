"""SQLite persistence for backtest task history and user configurations."""

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from backend.config import settings


class Base(DeclarativeBase):
    pass


class BacktestRecord(Base):
    """Stores parameterized backtest runs for ablation comparison."""

    __tablename__ = "backtest_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    params_json: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    elapsed_ms: Mapped[float] = mapped_column(Float, nullable=False)
    note: Mapped[str] = mapped_column(String(200), default="")


class BacktestSnapshot(Base):
    """Stores the original output separately from list metadata."""

    __tablename__ = "backtest_snapshots"

    run_id: Mapped[int] = mapped_column(ForeignKey("backtest_records.id"), primary_key=True)
    mode: Mapped[str] = mapped_column(String(10), nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)


connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
