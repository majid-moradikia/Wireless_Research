"""Verify the frozen audio source and identify the native decoder before replay."""

from contextlib import contextmanager
import ctypes as ct
import ctypes.util
import hashlib
import os
from pathlib import Path
import zipfile

# Independent of the output JSON that a rebuild writes. See REPRODUCIBILITY.md.
ARCHIVE_SHA256 = "89d07602e35a275947f42b47670edac7901fb68906d3bad5529d9038f46627df"


@contextmanager
def verified_archive(path):
    """Check the original Stage 22 ZIP, then read from the same open handle."""
    with Path(path).open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != ARCHIVE_SHA256:
            raise ValueError(
                f"Stage 22 archive SHA-256 mismatch. Expected {ARCHIVE_SHA256}, got {actual}."
            )
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            yield archive


class _DlInfo(ct.Structure):
    """POSIX dladdr result. Only the shared-object pathname is used."""

    _fields_ = [("filename", ct.c_char_p), ("base", ct.c_void_p),
                ("symbol", ct.c_char_p), ("address", ct.c_void_p)]


def _decoder_path(library):
    """Resolve the actual DLL handle or the shared object containing lc3_decode."""
    if os.name == "nt":
        # Use the module handle even when the loader has redirected a DLL.
        filename = ct.create_unicode_buffer(32768)
        get_name = ct.WinDLL("kernel32").GetModuleFileNameW
        get_name.argtypes = [ct.c_void_p, ct.c_wchar_p, ct.c_uint32]
        get_name.restype = ct.c_uint32
        size = get_name(library._handle, filename, len(filename))
        if not 0 < size < len(filename):
            raise OSError("GetModuleFileNameW could not identify the loaded decoder")
        return Path(filename.value)

    # The system loader often receives a bare soname. Resolve its function
    # address instead of guessing which installed copy supplied the decoder.
    dl = ct.CDLL(None)
    if not hasattr(dl, "dladdr"):
        dl = ct.CDLL(ctypes.util.find_library("dl"))
    info = _DlInfo()
    dl.dladdr.argtypes = [ct.c_void_p, ct.POINTER(_DlInfo)]
    dl.dladdr.restype = ct.c_int
    if not dl.dladdr(ct.cast(library.lc3_decode, ct.c_void_p), ct.byref(info)) or not info.filename:
        raise OSError("dladdr could not identify the loaded decoder")
    return Path(os.fsdecode(info.filename))


def decoder_provenance(codec):
    """Require a readable resolved binary and cross-check any loader digest.

    The inherited NativeLC3 adapter fingerprints explicitly configured files.
    On a system lookup, it leaves the digest unset. In both cases verify the
    loaded module before any decoding and keep workstation paths out of JSON.
    """
    try:
        path = _decoder_path(codec._lib)
        if not path.is_absolute():
            raise OSError("Decoder lookup returned a relative path")
        path = path.resolve(strict=True)
        with path.open("rb") as binary:
            digest = hashlib.file_digest(binary, "sha256").hexdigest()
    except (AttributeError, OSError) as exc:
        raise RuntimeError(
            "Cannot verify loaded LC3 decoder. Check PAPER01_LC3_DIR and the loaded library."
        ) from exc
    if codec.sha256 is not None and digest != codec.sha256:
        raise RuntimeError("Loaded LC3 binary differs from the configured decoder SHA-256")
    return {"liblc3_sha256": digest, "liblc3_filename": path.name}
