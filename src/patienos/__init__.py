"""PatienOS: a voice-driven virtual patient for practicing history taking."""


def main() -> None:
    """Start the Pipecat development server (WebRTC + prebuilt UI at /client)."""
    import sys

    from dotenv import load_dotenv

    load_dotenv()

    # shortcut: importing the runner re-loads .env with override=True and later resets
    # logging to DEBUG (system prompt included). Fine: this console is developer-only.
    from pipecat.runner.run import app
    from pipecat.runner.run import main as run_pipecat

    from patienos.api import router
    from patienos.bot import bot, create_services
    from patienos.config import get_settings
    from patienos.session import build_session

    # Fail now on missing keys or default case files, not when a browser connects.
    settings = get_settings()
    try:
        create_services(settings, build_session(settings))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"patienos: cannot start: {e}")

    _add_debrief_routes(settings)

    # The Pipecat runner looks for a `bot` function on the `__main__` module,
    # which for a console script is the generated wrapper, not this package.
    sys.modules["__main__"].bot = bot
    app.include_router(router)  # /api/... for the custom frontend, same port as /start
    _serve_frontend(app)
    run_pipecat()


def _add_debrief_routes(settings) -> None:
    """Serve post-call dashboards: /debrief (list) and /debrief/{session_id}."""
    from html import escape

    from fastapi import HTTPException
    from fastapi.responses import HTMLResponse
    from pipecat.runner.run import app

    from patienos.dashboard import render_dashboard
    from patienos.debrief import load_report

    @app.get("/debrief", response_class=HTMLResponse, include_in_schema=False)
    async def debrief_index() -> str:
        files = sorted(
            settings.debriefs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        items = "".join(
            f'<li><a href="/debrief/{escape(p.stem)}">{escape(p.stem)}</a></li>' for p in files
        )
        return (
            "<!doctype html><meta charset='utf-8'><title>Debriefs</title>"
            "<body style='font-family:system-ui;padding:24px'><h1>Session debriefs</h1>"
            f"<ul>{items or '<li>No sessions yet. Finish a call first.</li>'}</ul>"
        )

    @app.get("/debrief/{session_id}", response_class=HTMLResponse, include_in_schema=False)
    async def debrief_page(session_id: str) -> str:
        report = load_report(settings, session_id)
        if report is None:
            # The extraction takes a few seconds after hang-up.
            raise HTTPException(404, "No debrief for this session (yet). Retry in a few seconds.")
        return render_dashboard(report)


def _serve_frontend(app) -> None:
    """Serve the built web app (`frontend/dist`) at /app, on the same port as the API."""
    from fastapi.staticfiles import StaticFiles
    from loguru import logger

    from patienos.config import PROJECT_ROOT

    dist = PROJECT_ROOT / "frontend" / "dist"
    if not (dist / "index.html").is_file():
        logger.info("Web app not built: run `npm install && npm run build` in frontend/")
        return
    app.mount("/app", StaticFiles(directory=dist, html=True), name="app")
    logger.info("Web app: http://localhost:7860/app/")
