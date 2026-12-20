from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.services import build_services


def test_lancedb_path_environment_variable(tmp_path, monkeypatch):
    custom_path = tmp_path / "from-env"
    monkeypatch.setenv("KB_LANCEDB_PATH", str(custom_path))

    settings = Settings(_env_file=None)

    assert settings.vector_store_path == custom_path


async def test_defaults_to_persistent_lancedb(tmp_path):
    settings = Settings(data_dir=tmp_path, rerank_enabled=False, _env_file=None)

    assert settings.vector_store_path == tmp_path / "lancedb"
    services = await build_services(settings)
    try:
        assert settings.vector_store_path.is_dir()
        assert await services.store.count() == 0
    finally:
        await services.close()


async def test_lancedb_path_can_be_overridden(tmp_path):
    custom_path = tmp_path / "shared-index"
    settings = Settings(
        data_dir=tmp_path,
        lancedb_path=custom_path,
        rerank_enabled=False,
        _env_file=None,
    )

    services = await build_services(settings)
    try:
        assert settings.vector_store_path == custom_path
        assert custom_path.is_dir()
    finally:
        await services.close()
