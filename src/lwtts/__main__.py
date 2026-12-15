"""CLI entry point: python -m lwtts [--config config.yaml] [--host H] [--port P]."""
from __future__ import annotations

import argparse
import logging
import threading

import uvicorn

from .config import load_config
from .registry import Registry
from .server import create_app

log = logging.getLogger("lwtts")


def _watchdog(app, stop: threading.Event, every: float = 20.0) -> None:
    """Periodic housekeeping: unload idle engines, drop expired queue jobs."""
    registry: Registry = app.state.registry
    jobs = app.state.queue
    while not stop.wait(every):
        try:
            dropped = registry.unload_idle()
            if dropped:
                log.info("idle unload: %s", ", ".join(dropped))
            if app.state.stt.unload_idle():
                log.info("idle unload: stt")
            jobs.cleanup()
        except Exception:  # noqa: BLE001 - housekeeping must never kill the server
            log.exception("watchdog step failed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lwtts", description="lightweight-tts-server")
    ap.add_argument("--config", help="path to config.yaml (default ./config.yaml or $LWTT_CONFIG)")
    ap.add_argument("--host", help="override server.host")
    ap.add_argument("--port", type=int, help="override server.port")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port

    registry = Registry(cfg)
    app = create_app(cfg, registry)
    stop = threading.Event()
    threading.Thread(target=_watchdog, args=(app, stop), daemon=True, name="lwtts-watchdog").start()
    if cfg.prewarm.engine:
        try:
            registry.ensure_loaded(cfg.prewarm.engine)
        except Exception as e:  # noqa: BLE001 - a failed prewarm is not fatal
            log.warning("prewarm %s failed: %s", cfg.prewarm.engine, e)
    try:
        uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="warning")
    finally:
        stop.set()
        app.state.queue.shutdown()
        app.state.registry.unload_all()
        app.state.stt.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
