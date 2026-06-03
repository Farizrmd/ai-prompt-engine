"""Database models for prompt storage and versioning."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import create_engine, Column, String, Text, Integer, Float, DateTime, JSON, ForeignKey, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

from ..config import settings

engine = create_engine(settings.database_url, echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Prompt(Base):
    __tablename__ = "prompts"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False, index=True)
    description = Column(Text, default="")
    category = Column(String, default="general", index=True)
    tags = Column(JSON, default=list)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    versions = relationship("PromptVersion", back_populates="prompt", order_by="PromptVersion.version.desc()")
    experiments = relationship("Experiment", back_populates="prompt")


class PromptVersion(Base):
    __tablename__ = "prompt_versions"

    id = Column(String, primary_key=True)
    prompt_id = Column(String, ForeignKey("prompts.id"), nullable=False, index=True)
    version = Column(Integer, nullable=False)
    template = Column(Text, nullable=False)
    variables = Column(JSON, default=list)  # List of variable names
    system_message = Column(Text, default="")
    model = Column(String, default="")
    temperature = Column(Float, default=0.7)
    max_tokens = Column(Integer, default=2048)
    notes = Column(Text, default="")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    prompt = relationship("Prompt", back_populates="versions")


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True)
    prompt_id = Column(String, ForeignKey("prompts.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    description = Column(Text, default="")
    status = Column(String, default="draft")  # draft, running, completed
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    prompt = relationship("Prompt", back_populates="experiments")
    variants = relationship("ExperimentVariant", back_populates="experiment")
    runs = relationship("ExperimentRun", back_populates="experiment")


class ExperimentVariant(Base):
    __tablename__ = "experiment_variants"

    id = Column(String, primary_key=True)
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    version_id = Column(String, ForeignKey("prompt_versions.id"), nullable=False)
    weight = Column(Float, default=1.0)  # Traffic weight for A/B split

    experiment = relationship("Experiment", back_populates="variants")
    runs = relationship("ExperimentRun", back_populates="variant")


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(String, primary_key=True)
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False, index=True)
    variant_id = Column(String, ForeignKey("experiment_variants.id"), nullable=False, index=True)
    input_data = Column(JSON, default=dict)
    output = Column(Text, default="")
    latency_ms = Column(Float, default=0)
    tokens_used = Column(Integer, default=0)
    score = Column(Float, nullable=True)  # User-defined quality score
    feedback = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiment = relationship("Experiment", back_populates="runs")
    variant = relationship("ExperimentVariant", back_populates="runs")


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)


def get_db():
    """Get a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
