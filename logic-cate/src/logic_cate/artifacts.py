"""Deterministic, pickle-free artifact serialization and checksum verification."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """UTF-8, sorted keys, LF newlines, finite JSON numbers only."""
    Path(path).write_bytes((json.dumps(value, sort_keys=True, indent=2,
        ensure_ascii=True, allow_nan=False)+'\n').encode('utf-8'))


def write_npz(path, **arrays):
    """Byte-stable NPY arrays in an uncompressed, timestamp-free ZIP container.

    Keys are simple identifiers. Object arrays are forbidden. Arrays are saved
    in C order and little-endian form; ZIP metadata and entry order are fixed.
    Compression is deliberately omitted to avoid zlib-version dependence.
    """
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, raw in sorted(arrays.items()):
            if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name):
                raise ValueError('array keys must be simple identifiers')
            a = np.asarray(raw)
            if a.dtype.hasobject: raise ValueError('object arrays are not permitted')
            a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<'), copy=False)) if a.ndim else a.astype(a.dtype.newbyteorder('<'))
            stream = io.BytesIO()
            np.lib.format.write_array(stream, a, version=(1, 0), allow_pickle=False)
            entry = zipfile.ZipInfo(name+'.npy', date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3; entry.external_attr = 0o100644 << 16
            archive.writestr(entry, stream.getvalue())


def verify_manifest(root, files):
    """Verify a relative-path SHA-256 mapping; reject escapes and symlinks."""
    root = Path(root).resolve()
    for name, expected in sorted(files.items()):
        rel = PurePosixPath(name)
        if '\\' in name or ':' in name or rel.is_absolute() or '..' in rel.parts:
            raise ValueError('unsafe artifact path: '+name)
        p = root.joinpath(*rel.parts)
        if not p.resolve().is_relative_to(root) or p.is_symlink():
            raise ValueError('artifact path escapes root: '+name)
        if not p.is_file() or sha256(p) != expected:
            raise ValueError('missing or changed artifact: '+name)
    return len(files)
