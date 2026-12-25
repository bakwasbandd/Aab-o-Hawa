import numpy as np
import pandas as pd
import pytest

from aabohawa.ingest.fuse import source_columns


@pytest.fixture
def sources():
    """20 days of random but realistic source values, with nothing missing."""
    hours = pd.date_range("2026-01-01", periods=480, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.uniform(5, 30, (480, len(source_columns()))), index=hours, columns=source_columns()
    )
    directions = [column for column in frame if column.startswith("wind_direction")]
    frame[directions] = rng.uniform(0, 360, (480, len(directions)))
    return frame
