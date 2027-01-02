"""Inside a runner container on AWS, where nobody can copy files in or out from outside:

    PUT /job    the job archive; starts isolation/job.py. Only once
    GET /job    202 while it runs, then the result archive, or 500 with the reason

Only the worker can reach this port (security group). Code of the job can too, from inside, but
finds nothing that is not already its own: one container, one job. The worker stops the
container; if the worker is gone, the container ends by itself."""

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse

from agentic_qa_server.isolation.protocol import MAX_IN

PORT = 8090
NO_JOB_S = 600
LIFETIME_S = 45 * 60  # longer than any job may take (launcher: 30 min; worker: install on top)


def job_env() -> dict[str, str]:
    """AWS's own variables are of no use to a test."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "ECS_"))}


class Job:
    def __init__(self, transfer: Path, argv: list[str]) -> None:
        self.transfer, self.argv = transfer, argv
        self.process: subprocess.Popen[bytes] | None = None
        self.taken = False

    def start(self) -> None:
        with (self.transfer / "log").open("wb") as log:
            self.process = subprocess.Popen(  # noqa: S603 (fixed argv)
                self.argv, env=job_env(), stdout=log, stderr=subprocess.STDOUT
            )

    def problem(self, code: int) -> str:
        if code in (137, -9):
            return "the runner stopped: it ran out of memory"
        log = (self.transfer / "log").read_bytes()[-800:].decode(errors="replace")
        print(f"job exit {code}: {log}", file=sys.stderr, flush=True)
        return f"the runner stopped: exit code {code}"


def create_app(transfer: Path | None = None, argv: list[str] | None = None) -> FastAPI:
    if transfer is None:
        from agentic_qa_server.isolation.job import TRANSFER

        transfer = TRANSFER
    job = Job(transfer, argv or [sys.executable, "-m", "agentic_qa_server.isolation.job"])
    app = FastAPI(docs_url=None, openapi_url=None)

    @app.put("/job", status_code=202)
    async def put(request: Request) -> None:
        if job.taken:
            raise HTTPException(409, "this runner already has a job")
        job.taken = True
        size = 0
        with (job.transfer / "in.tar.gz").open("wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_IN:
                    raise HTTPException(413, "the job's files are too large")
                file.write(chunk)
        job.start()

    @app.get("/job")
    def get() -> Any:
        code = job.process.poll() if job.process else None
        if code is None:
            return Response(status_code=202)
        out = job.transfer / "out.tar.gz"
        if code != 0 or not out.is_file():
            raise HTTPException(500, job.problem(code))
        return FileResponse(out, media_type="application/gzip")

    def leave() -> None:
        if not job.taken:
            os._exit(0)

    for seconds, end in ((NO_JOB_S, leave), (LIFETIME_S, lambda: os._exit(1))):
        timer = threading.Timer(seconds, end)
        timer.daemon = True
        timer.start()
    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=PORT, access_log=False)  # noqa: S104 (only the worker gets in)


if __name__ == "__main__":
    main()
