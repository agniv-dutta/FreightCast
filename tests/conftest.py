import pytest


@pytest.fixture
def tiny_df():
    import pandas as pd

    return pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
