import numpy as np
import pandas as pd
import numpy.testing as npt
import pytest
from unittest import mock
from importlib import reload

from pulse2percept import datasets


def _is_beyeler2019_not_available():
    try:
        datasets.fetch_beyeler2019(download_if_missing=False)
        return False
    except IOError:
        return True


@pytest.mark.skipif(
    _is_beyeler2019_not_available(),
    reason='Download (or refresh) the Beyeler2019 dataset to run this test'
)
def test_fetch_beyeler2019():
    data = datasets.fetch_beyeler2019(shuffle=False)

    # Check that the result is a DataFrame
    assert isinstance(data, pd.DataFrame), "Data is not a DataFrame"

    # Check that all expected columns are present
    expected_columns = [
        'subject', 'amp', 'area', 'compactness', 'date', 'eccentricity',
        'electrode', 'filename', 'freq', 'image', 'orientation', 'pdur',
        'stim_class', 'x_center', 'y_center', 'img_shape',
        'xrange', 'yrange', 'implant_type_str', 'implant_x', 'implant_y',
        'implant_rot'
    ]
    assert all(col in data.columns for col in expected_columns), "Missing columns in DataFrame"

    # Verify DataFrame shape
    assert data.shape == (400, 22), f"Unexpected shape: {data.shape}"

    # Check unique subjects
    assert sorted(data.subject.unique()) == ['S1', 'S2', 'S3', 'S4'], "Unexpected subjects"

    # Check 'xrange' for S1
    s1_xrange = list(data[data.subject == 'S1'].xrange.unique())
    assert s1_xrange == [(-36.9, 36.9)], f"Unexpected xrange for S1: {s1_xrange}"

    # Check 'img_shape' for S1 and non-S1 subjects
    s1_img_shape = list(data[data.subject == 'S1'].img_shape.unique())
    non_s1_img_shape = list(data[data.subject != 'S1'].img_shape.unique())
#     assert s1_img_shape == [(192, 192)], f"Unexpected img_shape for S1: {s1_img_shape}"
    assert non_s1_img_shape == [(384, 512)], f"Unexpected img_shape for non-S1: {non_s1_img_shape}"

    # Subset selection:
    subset = datasets.fetch_beyeler2019(subjects='S2')
    npt.assert_equal(subset.shape, (110, 22))
    subset = datasets.fetch_beyeler2019(subjects=['S2', 'S3'])
    npt.assert_equal(subset.shape, (200, 22))
    subset = datasets.fetch_beyeler2019(subjects='invalid')
    npt.assert_equal(subset.shape, (0, 22))
    subset = datasets.fetch_beyeler2019(electrodes=['A1'])
    npt.assert_equal(subset.shape, (10, 22))
    subset = datasets.fetch_beyeler2019(electrodes=['A1', 'C3'])
    npt.assert_equal(subset.shape, (20, 22))
    subset = datasets.fetch_beyeler2019(electrodes='invalid')
    npt.assert_equal(subset.shape, (0, 22))

    # Shuffle dataset (index will always be range(400), but rows are shuffled):
    data = datasets.fetch_beyeler2019(shuffle=True, random_state=42)
    npt.assert_equal(data.loc[0, 'subject'], 'S3')
    npt.assert_equal(data.loc[0, 'electrode'], 'A2')
    npt.assert_equal(data.loc[399, 'subject'], 'S2')
    npt.assert_equal(data.loc[399, 'electrode'], 'D4')

    with mock.patch.dict("sys.modules", {"pandas": {}}):
        with pytest.raises(ImportError):
            reload(datasets)
            datasets.fetch_beyeler2019()


def test_fetch_beyeler2019_missing_dependencies():
    """Missing h5py or pandas gives an ImportError before any download"""
    from pulse2percept.datasets import beyeler2019 as mod

    with mock.patch.object(mod, 'has_h5py', False):
        with pytest.raises(ImportError):
            mod.fetch_beyeler2019()

    with mock.patch.object(mod, 'has_pandas', False):
        with pytest.raises(ImportError):
            mod.fetch_beyeler2019()


def _write_beyeler2019(file_path, fields):
    """Write a synthetic 400-row file: 4 subjects, keys 'subject.field'"""
    h5py = pytest.importorskip('h5py')
    strings = {'subject', 'electrode', 'date', 'filename', 'stim_class'}
    with h5py.File(file_path, 'w') as f:
        for subject in ['S1', 'S2', 'S3', 'S4']:
            for field in fields:
                if field == 'image':
                    data = np.zeros((100, 2, 3), dtype=bool)
                elif field == 'subject':
                    data = np.array([subject] * 100, dtype=h5py.string_dtype())
                elif field in strings:
                    data = np.array(['A1'] * 100, dtype=h5py.string_dtype())
                else:
                    data = np.ones(100)
                f.create_dataset(f'{subject}.{field}', data=data)


def _no_network(*args, **kwargs):
    raise AssertionError('fetch_beyeler2019 tried to access the network')


@pytest.mark.parametrize('download_if_missing', [False, True])
def test_fetch_beyeler2019_legacy_cache(tmp_path, download_if_missing):
    """An outdated cached file (OSF 6v2tb) raises an IOError (#976)"""
    from pulse2percept.datasets import base, beyeler2019 as mod
    pytest.importorskip('h5py')
    file_path = tmp_path / 'beyeler2019.h5'
    _write_beyeler2019(file_path, mod._LEGACY_FIELDS)
    before = (file_path.read_bytes(), file_path.stat().st_mtime_ns)
    with mock.patch.object(base, 'fetch_url', _no_network), \
            mock.patch.object(base, 'has_network', _no_network), \
            mock.patch.object(base, 'osf_is_reachable', _no_network):
        with pytest.raises(IOError, match='outdated version'):
            mod.fetch_beyeler2019(data_path=str(tmp_path),
                                  download_if_missing=download_if_missing)
    # The cached file is neither deleted, nor overwritten, nor re-downloaded:
    assert (file_path.read_bytes(), file_path.stat().st_mtime_ns) == before


def test_fetch_beyeler2019_current_cache(tmp_path):
    """The current schema loads offline; other broken files are not 'legacy'"""
    from pulse2percept.datasets import base, beyeler2019 as mod
    pytest.importorskip('h5py')
    fields = mod._LEGACY_FIELDS | {'xrange_x', 'xrange_y', 'yrange_x',
                                   'yrange_y'}
    with mock.patch.object(base, 'fetch_url', _no_network), \
            mock.patch.object(base, 'has_network', _no_network), \
            mock.patch.object(base, 'osf_is_reachable', _no_network):
        # No cached file and no download allowed:
        with pytest.raises(IOError, match='No local file'):
            mod.fetch_beyeler2019(data_path=str(tmp_path),
                                  download_if_missing=False)
        _write_beyeler2019(tmp_path / 'beyeler2019.h5', fields)
        data = mod.fetch_beyeler2019(data_path=str(tmp_path),
                                     download_if_missing=False)
        npt.assert_equal(data.shape, (400, 22))
        npt.assert_equal(data[data.subject == 'S1'].xrange.unique().tolist(),
                         [(-36.9, 36.9)])
        # A file missing only some of the fields is not the legacy version:
        _write_beyeler2019(tmp_path / 'beyeler2019.h5', fields - {'xrange_x'})
        with pytest.raises(KeyError):
            mod.fetch_beyeler2019(data_path=str(tmp_path),
                                  download_if_missing=False)
