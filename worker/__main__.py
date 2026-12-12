"""Start the cloud worker on the pod: ``python -m worker``.

Reads the session from env vars set by the app when it created the pod: ``AIP_TOKEN``
(required), ``AIP_DEADLINE`` (unix time) and ``AIP_IDLE_S``. Any crash exits the process, and
the pod (created with ``terminateOnExit``) is then terminated by Runpod.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

from engine.cloud import protocol as p


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log = logging.getLogger("worker")
    token = os.environ.get(p.TOKEN_ENV, "")
    if not token:
        log.error("%s is not set: refusing to start", p.TOKEN_ENV)
        return 2
    deadline = float(os.environ[p.DEADLINE_ENV]) if os.environ.get(p.DEADLINE_ENV) else None
    idle_s = float(os.environ.get(p.IDLE_ENV, "120"))
    data_dir = Path(os.environ.get("AIP_DATA_DIR", "/workspace/aip"))

    from worker.server import WorkerServer, serve_forever
    from worker.watchdog import Watchdog

    watchdog = Watchdog(deadline, idle_s).start()
    server = WorkerServer(token, data_dir, watchdog)
    direct = None
    if os.environ.get(p.TLS_CERT_ENV) and os.environ.get(p.TLS_KEY_ENV):
        from engine.cloud.tls import server_context

        direct = server_context(os.environ[p.TLS_CERT_ENV], os.environ[p.TLS_KEY_ENV],
                                data_dir / "tls")  # fmt: skip

    async def both() -> None:
        tasks = [serve_forever(server)]
        if direct is not None:  # straight to the public IP, skipping the proxy (less delay)
            tasks.append(serve_forever(server, port=p.DIRECT_PORT, ssl=direct))
        await asyncio.gather(*tasks)

    try:
        asyncio.run(both())
    except Exception:
        log.exception("worker crashed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
