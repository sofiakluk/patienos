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
    _serve_media(app, settings)
    run_pipecat()


def _add_debrief_routes(settings) -> None:
    """Serve post-call dashboards: /debrief (list) and /debrief/{session_id}."""
    import asyncio

    from fastapi.responses import HTMLResponse
    from pipecat.runner.run import app

    from patienos.dashboard import render_dashboard, render_index, render_pending
    from patienos.debrief import load_report, sample_report
    from patienos.diagnosis import load_diagnosis

    @app.get("/debrief-test", response_class=HTMLResponse, include_in_schema=False)
    async def debrief_test(ready: bool = False) -> str:
        """A sample debrief (scripted talk, real feelings engine) to style the page without a call.

        Plays the real flow: the page opens pending (the examiner "marking"), then
        fetches `?ready=1`, which answers with a scripted exam after a pretend wait.
        """
        report = sample_report(settings)
        if ready:
            await asyncio.sleep(5)
            return render_dashboard(report)
        pending = report.model_copy(update={"status": "pending", "exam": None})
        return render_dashboard(pending, poll="/debrief-test?ready=1")

    @app.get("/debrief", response_class=HTMLResponse, include_in_schema=False)
    async def debrief_index() -> str:
        files = sorted(
            settings.debriefs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        return render_index([p.stem for p in files])

    @app.get("/debrief/{session_id}", response_class=HTMLResponse, include_in_schema=False)
    async def debrief_page(session_id: str) -> HTMLResponse:
        report = load_report(settings, session_id)
        if report is None:
            # Saved a moment after hang-up (facts still pending); the page reloads itself.
            return HTMLResponse(render_pending(), status_code=404)
        return HTMLResponse(render_dashboard(report, load_diagnosis(settings, session_id)))


def _serve_media(app, settings) -> None:
    """Images shown with test results (case `investigations`), at /media.

    shortcut: served openly, so someone who guesses a file name sees an image
    before ordering its test. The result text never is; serve images through the
    conversation (only once ordered) if that matters.
    """
    import mimetypes

    from fastapi.staticfiles import StaticFiles

    # MultiCaRe images are WebP, which Windows' type registry often doesn't know.
    mimetypes.add_type("image/webp", ".webp")
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")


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
