import pytest

from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.services import build_qdrant_client, build_services


async def test_defaults_to_embedded_qdrant(tmp_path):
    settings = Settings(data_dir=tmp_path, rerank_enabled=False, _env_file=None)
    assert settings.qdrant_url is None
    services = await build_services(settings)
    try:
        assert (tmp_path / "qdrant").is_dir()
        assert await services.store.count() == 0
    finally:
        await services.close()
    # the embedded store must be reopenable once the first process has released it
    again = await build_services(settings)
    await again.close()


@pytest.mark.filterwarnings("ignore:Failed to obtain server version")
async def test_remote_url_is_used_when_set(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        qdrant_url="https://example.cloud.qdrant.io:6333",
        qdrant_api_key="secret",
        _env_file=None,
    )
    client = build_qdrant_client(settings)
    try:
        assert not (tmp_path / "qdrant").exists()
        assert client._client.rest_uri.startswith("https://example.cloud.qdrant.io")
    finally:
        await client.close()
