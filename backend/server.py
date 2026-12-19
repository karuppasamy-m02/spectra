"""Flask application factory and entrypoint for SPECTRA AI."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify
from flask_cors import CORS

# Allow running directly as `python backend/server.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.api.routes import create_api_blueprint
from backend.config import SpectraConfig, load_config
from backend.services.runtime import SpectraRuntime


def configure_logging(config: SpectraConfig) -> None:
    log_dir = config.resolve_path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "spectra_backend.log"
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def create_app(
    config: Optional[SpectraConfig] = None,
    start_workers: bool = True,
) -> Flask:
    cfg = config or load_config()
    configure_logging(cfg)

    app = Flask(__name__)
    # Restrict CORS to local development origins by default.
    CORS(app, resources={r"/api/*": {"origins": ["http://localhost:*", "http://127.0.0.1:*"]}})

    runtime = SpectraRuntime(cfg, start_workers=start_workers)
    app.config["SPECTRA_RUNTIME"] = runtime
    app.config["SPECTRA_CONFIG"] = cfg

    # Unversioned and versioned API blueprints pointing to the same runtime
    app.register_blueprint(create_api_blueprint(name="api", url_prefix="/api"))
    app.register_blueprint(create_api_blueprint(name="api_v1", url_prefix="/api/v1"))

    @app.route("/", methods=["GET"])
    def root():
        return jsonify(
            {
                "service": "SPECTRA AI",
                "full_name": "Smart Perception and Environmental Control for Robotic Autonomy",
                "api_health": "/api/system/health",
                "api_v1_health": "/api/v1/system/health",
            }
        )

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"ok": False, "error": "Endpoint not found."}), 404

    @app.errorhandler(500)
    def internal_error(_err):
        return jsonify({"ok": False, "error": "Internal server error."}), 500

    return app


def main() -> None:
    cfg = load_config()
    app = create_app(cfg, start_workers=True)
    runtime: SpectraRuntime = app.config["SPECTRA_RUNTIME"]
    try:
        app.run(host=cfg.host, port=cfg.port, debug=cfg.debug, use_reloader=False, threaded=True)
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    main()
