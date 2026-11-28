"""PatienOS: a voice-driven virtual patient for practicing history taking."""


def main() -> None:
    """Start the Pipecat development server (WebRTC + prebuilt UI at /client)."""
    import sys

    from dotenv import load_dotenv

    load_dotenv(override=True)

    from pipecat.runner.run import main as run_pipecat

    from patienos.bot import bot

    # The Pipecat runner looks for a `bot` function on the `__main__` module,
    # which for a console script is the generated wrapper, not this package.
    sys.modules["__main__"].bot = bot
    run_pipecat()
