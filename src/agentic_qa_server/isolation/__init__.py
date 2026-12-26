"""Where generated and customer code runs (H5-H7): one container per job.

    worker ──► launcher ──► runner container ──► egress proxy ──► the customer's test URL
    (secrets)  (Docker)     (hostile code)       (allow-list)

runner.py     worker side: the engine's run/gate/browser functions, over the launcher
launcher.py   the only service that may use Docker; starts hardened containers, nothing else
job.py        entry point inside the container
egress.py     the proxy: a run's origins only, never a private address
protocol.py   what travels between them
"""
