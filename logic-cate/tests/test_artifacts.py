import numpy as np
import pytest
from logic_cate.artifacts import write_json, write_npz, sha256, verify_manifest


def test_npz_and_json_are_byte_stable(tmp_path):
    x = np.arange(12, dtype='>f8').reshape(4, 3)
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    write_npz(a, x=x, t=np.array([0, 1]), scalar=np.array(4))
    write_npz(b, scalar=np.array(4), t=np.array([0, 1]), x=np.array(x, dtype='<f8', order='F'))
    assert a.read_bytes() == b.read_bytes()
    with np.load(a, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['x'], x)
        assert saved['scalar'].shape == ()
    write_json(tmp_path/'a.json', {'b':2, 'a':1})
    write_json(tmp_path/'b.json', {'a':1, 'b':2})
    assert (tmp_path/'a.json').read_bytes() == (tmp_path/'b.json').read_bytes()
    assert b'\r' not in (tmp_path/'a.json').read_bytes()


def test_manifest_detects_tampering_and_escape(tmp_path):
    p = tmp_path/'x';p.write_bytes(b'original');h=sha256(p)
    assert verify_manifest(tmp_path, {'x':h}) == 1
    p.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):verify_manifest(tmp_path, {'x':h})
    with pytest.raises(ValueError, match='unsafe'):verify_manifest(tmp_path, {'../x':h})


def test_no_pickle_arrays(tmp_path):
    with pytest.raises(ValueError, match='object'):
        write_npz(tmp_path/'bad.npz', x=np.array([object()]))
