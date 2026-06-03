"""A/B testing engine for prompt variants."""

import random
import uuid
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from ..database import Experiment, ExperimentVariant, ExperimentRun, PromptVersion
from ..templates.engine import execute_prompt_with_stats, PromptTemplate


@dataclass
class ABTestResult:
    variant_id: str
    variant_name: str
    runs: int = 0
    avg_score: float = 0.0
    avg_latency_ms: float = 0.0
    avg_tokens: float = 0.0
    score_std: float = 0.0


class ABTestEngine:
    """Manages A/B testing experiments for prompt templates."""

    def __init__(self, db: Session):
        self.db = db

    def create_experiment(
        self,
        prompt_id: str,
        name: str,
        description: str = "",
    ) -> Experiment:
        """Create a new A/B test experiment."""
        experiment = Experiment(
            id=str(uuid.uuid4()),
            prompt_id=prompt_id,
            name=name,
            description=description,
            status="draft",
        )
        self.db.add(experiment)
        self.db.commit()
        self.db.refresh(experiment)
        return experiment

    def add_variant(
        self,
        experiment_id: str,
        name: str,
        version_id: str,
        weight: float = 1.0,
    ) -> ExperimentVariant:
        """Add a variant to an experiment."""
        variant = ExperimentVariant(
            id=str(uuid.uuid4()),
            experiment_id=experiment_id,
            name=name,
            version_id=version_id,
            weight=weight,
        )
        self.db.add(variant)
        self.db.commit()
        self.db.refresh(variant)
        return variant

    def start_experiment(self, experiment_id: str) -> Experiment:
        """Start an experiment."""
        exp = self.db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")
        exp.status = "running"
        self.db.commit()
        return exp

    def stop_experiment(self, experiment_id: str) -> Experiment:
        """Stop an experiment."""
        exp = self.db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not exp:
            raise ValueError(f"Experiment {experiment_id} not found")
        exp.status = "completed"
        self.db.commit()
        return exp

    def _select_variant(self, experiment_id: str) -> ExperimentVariant:
        """Select a variant using weighted random selection."""
        variants = (
            self.db.query(ExperimentVariant)
            .filter(ExperimentVariant.experiment_id == experiment_id)
            .all()
        )
        if not variants:
            raise ValueError("No variants in experiment")

        weights = [v.weight for v in variants]
        return random.choices(variants, weights=weights, k=1)[0]

    async def run_single(
        self,
        experiment_id: str,
        input_data: dict,
        score: Optional[float] = None,
    ) -> ExperimentRun:
        """Run a single test through the experiment."""
        variant = self._select_variant(experiment_id)
        version = self.db.query(PromptVersion).filter(
            PromptVersion.id == variant.version_id
        ).first()

        if not version:
            raise ValueError(f"Version {variant.version_id} not found")

        # Render and execute
        template = PromptTemplate(
            template=version.template,
            system_message=version.system_message,
        )
        rendered = template.render(**input_data)
        system = template.render_system(**input_data)

        result = await execute_prompt_with_stats(
            prompt=rendered,
            system_message=system,
            model=version.model or "",
            temperature=version.temperature,
            max_tokens=version.max_tokens,
        )

        # Record the run
        run = ExperimentRun(
            id=str(uuid.uuid4()),
            experiment_id=experiment_id,
            variant_id=variant.id,
            input_data=input_data,
            output=result["output"],
            latency_ms=result["latency_ms"],
            tokens_used=result["tokens_used"],
            score=score,
        )
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def get_results(self, experiment_id: str) -> list[ABTestResult]:
        """Get aggregated results for an experiment."""
        variants = (
            self.db.query(ExperimentVariant)
            .filter(ExperimentVariant.experiment_id == experiment_id)
            .all()
        )

        results = []
        for variant in variants:
            runs = (
                self.db.query(ExperimentRun)
                .filter(ExperimentRun.variant_id == variant.id)
                .all()
            )

            scores = [r.score for r in runs if r.score is not None]
            latencies = [r.latency_ms for r in runs]
            tokens = [r.tokens_used for r in runs]

            result = ABTestResult(
                variant_id=variant.id,
                variant_name=variant.name,
                runs=len(runs),
                avg_score=sum(scores) / len(scores) if scores else 0.0,
                avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
                avg_tokens=sum(tokens) / len(tokens) if tokens else 0.0,
            )

            if len(scores) > 1:
                mean = result.avg_score
                result.score_std = (sum((s - mean) ** 2 for s in scores) / (len(scores) - 1)) ** 0.5

            results.append(result)

        return sorted(results, key=lambda r: r.avg_score, reverse=True)
