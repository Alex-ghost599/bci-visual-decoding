import io
import os
import pickle

import numpy as np
import pytest

from bci.raw.alljoined import load_restricted


def test_restricted_unpickler_loads_numpy_dict():
    d = {"preprocessed_eeg_data": np.arange(12, dtype=np.float64).reshape(1, 3, 4), "ch_names": ["Cz", "Oz", "Pz"]}
    out = load_restricted(io.BytesIO(pickle.dumps(d, protocol=5)))
    assert out["ch_names"] == ["Cz", "Oz", "Pz"]
    np.testing.assert_array_equal(out["preprocessed_eeg_data"], d["preprocessed_eeg_data"])


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_restricted_unpickler_refuses_code():
    with pytest.raises(pickle.UnpicklingError):
        load_restricted(io.BytesIO(pickle.dumps({"x": _Evil()})))
