import asyncio
import logging

from knowledge_base_mcp_server.ingestion.pipeline import IngestionPipeline
from knowledge_base_mcp_server.models import DocumentStatus, JobStatus
from knowledge_base_mcp_server.storage.registry import Registry

log = logging.getLogger(__name__)


class JobRunner:
    """Runs ingestion jobs in the background. Jobs run one at a time because enrichment and
    embedding share a single local Ollama instance."""

    def __init__(self, registry: Registry, pipeline: IngestionPipeline):
        self.registry = registry
        self.pipeline = pipeline
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    def submit(
        self,
        label: str,
        sources: list[str],
        domains: list[str],
        tags: list[str] | None = None,
        force: bool = False,
    ) -> str:
        job_id = self.registry.create_job(label, total=len(sources))
        task = asyncio.create_task(self._run(job_id, sources, domains, tags or [], force))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job_id

    async def _run(
        self, job_id: str, sources: list[str], domains: list[str], tags: list[str], force: bool
    ) -> None:
        results: list[dict] = []
        async with self._lock:
            self.registry.update_job(job_id, status=JobStatus.RUNNING)
            for i, source in enumerate(sources):

                async def on_stage(stage: str, i=i, source=source) -> None:
                    self.registry.update_job(
                        job_id, message=f"[{i + 1}/{len(sources)}] {stage}: {source}"
                    )

                result = await self.pipeline.ingest(source, domains, tags, force, on_stage)
                results.append({k: str(v) if k == "status" else v for k, v in result.items()})
                self.registry.update_job(job_id, progress=i + 1, results=results)

        failed = sum(1 for r in results if r["status"] == DocumentStatus.FAILED)
        status = JobStatus.FAILED if results and failed == len(results) else JobStatus.COMPLETED
        self.registry.update_job(
            job_id,
            status=status,
            message=f"{len(results) - failed} succeeded, {failed} failed",
        )

    async def wait(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        for task in self._tasks:
            task.cancel()
        await self.wait()
