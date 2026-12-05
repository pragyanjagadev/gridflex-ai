import pytest

from gridflex.config import Settings, load_scenario
from gridflex.services import GridFlexService


@pytest.fixture(scope="session")
def scenario():
    return load_scenario()


@pytest.fixture(scope="session")
def svc(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    s = Settings(data_dir=d, state_db=d / "state.sqlite", llm_model="")
    return GridFlexService(settings=s)


@pytest.fixture(scope="session")
def ctx(svc):
    from gridflex.schemas import FactoryContext
    return FactoryContext(tenant_id=svc.scenario.tenant_id, factory_id=svc.scenario.factory_id)
