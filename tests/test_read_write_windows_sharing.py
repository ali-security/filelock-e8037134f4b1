from __future__ import annotations

import os
import struct
import subprocess  # ruff:ignore[suspicious-subprocess-import]  # only fixed-argument, no-shell runs below
import sys
from contextlib import closing
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Final, ParamSpec, Protocol

import pytest

pytest.importorskip("sqlite3")

from filelock import ReadWriteLock
from filelock._read_write import _ForkSafeConnection
from tests.capability_marks import SKIP_ON_UNRELIABLE_PROCESS_SYNC
from tests.read_write_helpers import assert_read_write_lock_state

if sys.platform == "win32":  # pragma: win32 cover
    import ctypes
    from ctypes import wintypes

    from filelock._windows import _directory_is_private

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

pytestmark = SKIP_ON_UNRELIABLE_PROCESS_SYNC

_P = ParamSpec("_P")
_EVERYONE: Final[bytes] = bytes.fromhex("010100000000000100000000")
_SYSTEM: Final[bytes] = bytes.fromhex("010100000000000512000000")


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows directory is shared through its ACL")
@pytest.mark.parametrize(
    ("ace_type", "flags", "mask", "between", "trustee", "private"),
    [
        pytest.param(0, 0, 0x2, b"", _EVERYONE, False, id="allowed"),
        pytest.param(1, 0, 0x2, b"", _EVERYONE, True, id="denied"),
        pytest.param(2, 0, 0x2, b"", _EVERYONE, True, id="audit"),
        pytest.param(3, 0, 0x2, b"", _EVERYONE, True, id="alarm"),
        pytest.param(4, 0, 0x2, struct.pack("<HH", 1, 0) + _EVERYONE, _EVERYONE, False, id="allowed-compound"),
        pytest.param(5, 0, 0x2, bytes(4), _EVERYONE, False, id="allowed-object"),
        pytest.param(5, 0, 0x40, bytes(4), _EVERYONE, False, id="allowed-object-delete-child"),
        pytest.param(5, 0, 0x10000000, bytes(4), _EVERYONE, False, id="allowed-object-generic-all"),
        pytest.param(5, 0xB, 0x2, bytes(4), _EVERYONE, False, id="allowed-object-inherit-only"),
        pytest.param(5, 0, 0x120089, bytes(4), _EVERYONE, True, id="allowed-object-read"),
        pytest.param(6, 0, 0x2, bytes(4), _EVERYONE, True, id="denied-object"),
        pytest.param(7, 0, 0x2, bytes(4), _EVERYONE, True, id="audit-object"),
        pytest.param(9, 0, 0x2, b"", _EVERYONE, False, id="allowed-callback"),
        pytest.param(10, 0, 0x2, b"", _EVERYONE, True, id="denied-callback"),
        pytest.param(11, 0, 0x2, bytes(4), _EVERYONE, False, id="allowed-callback-object"),
        pytest.param(12, 0, 0x2, bytes(4), _EVERYONE, True, id="denied-callback-object"),
        pytest.param(13, 0, 0x2, b"", _EVERYONE, True, id="audit-callback"),
        pytest.param(0x11, 0, 0x2, b"", _EVERYONE, True, id="mandatory-label"),
        pytest.param(0x14, 0, 0x2, b"", _EVERYONE, True, id="process-trust-label"),
        pytest.param(0x16, 0, 0x2, b"", _EVERYONE, False, id="first-undefined"),
        pytest.param(0x20, 0, 0x2, b"", _EVERYONE, False, id="unknown"),
        pytest.param(0, 0, 0x2, b"", _SYSTEM, True, id="allowed-system"),
        # Only allowed and allowed-callback entries keep the SID right after the mask, so no other kind is trusted.
        pytest.param(5, 0, 0x2, bytes(4), _SYSTEM, False, id="allowed-object-system"),
    ],
)
def test_windows_directory_privacy_counts_every_entry_that_allows(  # pragma: win32 cover
    tmp_path: Path, ace_type: int, flags: int, mask: int, between: bytes, trustee: bytes, private: bool
) -> None:
    assert sys.platform == "win32"
    # Full control for OWNER RIGHTS keeps the directory removable once the test ends.
    owner_rights = bytes.fromhex("010100000000000304000000")
    entries = (
        struct.pack("<BBHI", 0, 0, 8 + len(owner_rights), 0x1F01FF)
        + owner_rights
        + struct.pack("<BBHI", ace_type, flags, 8 + len(between) + len(trustee), mask)
        + between
        + trustee
    )
    dacl = ctypes.create_string_buffer(struct.pack("<BBHHH", 4, 0, 8 + len(entries), 2, 0) + entries)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.SetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, *[ctypes.c_void_p] * 4]
    # SE_FILE_OBJECT; DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION drops the inherited entries.
    assert advapi32.SetNamedSecurityInfoW(os.fspath(tmp_path), 1, 0x80000004, None, None, dacl, None) == 0

    assert _directory_is_private(os.fspath(tmp_path)) is private


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows directory is shared through its ACL")
@pytest.mark.parametrize(
    "remove",
    [
        pytest.param(Path.unlink, id="unlink"),
        pytest.param(lambda path: path.rename(path.with_name("moved.db")), id="rename"),
    ],
)
def test_windows_shared_directory_keeps_the_database_name_while_connected(  # pragma: win32 cover
    everyone_writable_database: Path, remove: Callable[[Path], object]
) -> None:
    with closing(ReadWriteLock(everyone_writable_database, is_singleton=False)) as lock, lock.write_lock():
        with pytest.raises(PermissionError, match="WinError 32"):
            remove(everyone_writable_database)
        assert_read_write_lock_state(str(everyone_writable_database), "write", available=False)

    remove(everyone_writable_database)
    assert (everyone_writable_database.exists(), _link_directories(everyone_writable_database)) == (False, [])


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows directory is shared through its ACL")
@pytest.mark.parametrize(
    "boundary", [pytest.param("os.link", id="link"), pytest.param("sqlite3.connect", id="connect")]
)
def test_windows_shared_directory_failed_connect_releases_the_database_name(  # pragma: win32 cover
    everyone_writable_database: Path, mocker: MockerFixture, boundary: str
) -> None:
    mocker.patch(boundary, autospec=True, side_effect=OSError("cannot open database"))

    with pytest.raises(OSError, match="cannot open database"):
        ReadWriteLock(everyone_writable_database, is_singleton=False)

    assert list(everyone_writable_database.parent.iterdir()) == [everyone_writable_database]
    everyone_writable_database.unlink()


def _interrupt_before_hand_off(call: Callable[_P, None]) -> Callable[_P, None]:  # pragma: win32 cover
    @wraps(call)
    def interrupt(*_args: _P.args, **_kwargs: _P.kwargs) -> None:
        raise KeyboardInterrupt

    return interrupt


def _interrupt_after_hand_off(call: Callable[_P, None]) -> Callable[_P, None]:  # pragma: win32 cover
    @wraps(call)
    def interrupt(*args: _P.args, **kwargs: _P.kwargs) -> None:
        call(*args, **kwargs)
        raise KeyboardInterrupt

    return interrupt


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows directory is shared through its ACL")
@pytest.mark.parametrize(
    "interrupting",
    [
        pytest.param(_interrupt_before_hand_off, id="before-hand-off"),
        pytest.param(_interrupt_after_hand_off, id="after-hand-off"),
    ],
)
def test_windows_shared_directory_interrupted_connect_releases_the_database(  # pragma: win32 cover
    everyone_writable_database: Path,
    mocker: MockerFixture,
    interrupting: _Interrupting,
) -> None:
    interrupt = interrupting(_ForkSafeConnection.retain_link)
    mocker.patch.object(_ForkSafeConnection, "retain_link", autospec=True, side_effect=interrupt)

    with pytest.raises(KeyboardInterrupt):
        ReadWriteLock(everyone_writable_database, is_singleton=False)

    everyone_writable_database.unlink()
    assert list(everyone_writable_database.parent.iterdir()) == []


class _Interrupting(Protocol):
    def __call__(self, call: Callable[_P, None], /) -> Callable[_P, None]: ...


def _link_directories(database: Path) -> list[Path]:  # pragma: win32 cover
    return sorted(path for path in database.parent.iterdir() if path.name.startswith(".filelock-"))


@pytest.fixture
def everyone_writable_database(tmp_path: Path) -> Path:  # pragma: win32 cover
    shared = tmp_path / "shared"
    shared.mkdir()
    icacls = Path(os.environ["SYSTEMROOT"], "System32", "icacls.exe")
    subprocess.run([icacls, shared, "/grant", "*S-1-1-0:(OI)(CI)(M)"], capture_output=True, check=True)
    return shared / "lock.db"
