import asyncio

from api_router import check_status
from version import __version__


def test_status_reports_current_version_without_credentials(monkeypatch):
    # Make the test independent from a local .env that may hold real credentials.
    import api_router

    monkeypatch.setattr(api_router, "SILICONFLOW_API_KEY", None)
    monkeypatch.setattr(api_router, "MAGICK_API_KEY", None)
    status = asyncio.run(api_router.check_status())

    assert status["status"] == "healthy"
    assert status["version"] == __version__
    assert status["siliconflow_configured"] is False
    assert status["magick_configured"] is False
