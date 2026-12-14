import pytest

from recsys.data.sample import write_sample


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return write_sample(tmp_path_factory.mktemp("raw"), n_events=5_000, days=60)
