"""Test fixtures: a temporary SQLite database built through the REAL ingestion pipeline,
fed with synthetic files written in the exact ETA/SMARD source formats (tests stay hermetic)."""
import pytest

from gridflex import pipeline
from gridflex.config import Settings, load_scenario
from gridflex.services import GridFlexService
from synthetic_data import eta_format_csv, smard_format_csv


@pytest.fixture(scope="session")
def scenario():
    return load_scenario()


@pytest.fixture(scope="session")
def settings(tmp_path_factory, scenario):
    d = tmp_path_factory.mktemp("data")
    st = Settings(data_dir=d, raw_dir=d / "raw", db_path=d / "gridflex.sqlite", llm_model="")
    (st.raw_dir / "eta").mkdir(parents=True)
    (st.raw_dir / "smard").mkdir(parents=True)
    eta_format_csv(st.raw_dir / "eta" / scenario.data.eta_file)
    smard_format_csv(st.raw_dir / "smard" / pipeline.SMARD_FILE)
    pipeline.run(st, scenario, offline=True, dataset_kind="synthetic", log=lambda *_: None)
    return st


@pytest.fixture(scope="session")
def svc(settings, scenario):
    return GridFlexService(settings=settings, scenario=scenario)


@pytest.fixture(scope="session")
def ctx(svc):
    from gridflex.schemas import FactoryContext
    return FactoryContext(tenant_id=svc.scenario.tenant_id, factory_id=svc.scenario.factory_id)


@pytest.fixture(scope="session")
def test_day(svc):
    days = svc.available_delivery_dates()
    return days[len(days) // 2]
