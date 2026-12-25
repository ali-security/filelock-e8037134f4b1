"""How much one poll of a :class:`~filelock.SoftReadWriteLock` reads and removes, whatever a peer plants in its tree."""

from __future__ import annotations

import subprocess  # ruff:ignore[suspicious-subprocess-import]  # tracing state stays in a child interpreter
import sys
from errno import EIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest

from filelock import SoftFileLockProtocolError
from filelock._soft_rw import _protocol as protocol_mod
from filelock._soft_rw import _storage as storage_mod
from filelock._soft_rw._protocol import GenerationLog, Ledger, Participant, Snapshot, TreeReplacedError
from filelock._soft_rw._storage import OsFiles

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

_FIRST = "0123456789abcdef0123456789abcdef"
_SECOND = "fedcba9876543210fedcba9876543210"

pytestmark = pytest.mark.usefixtures("flushes")


@pytest.fixture
def lock_file(tmp_path: Path) -> str:
    return str(tmp_path / "x.lock")


@pytest.fixture
def files(lock_file: str) -> OsFiles:
    return OsFiles(lock_file)


@pytest.fixture
def root(lock_file: str) -> str:
    return f"{lock_file}.rw"


def _participant(
    files: OsFiles,
    lock_file: str,
    mode: Literal["read", "write"],
    *,
    stale_threshold: float = 100,
    clock: Callable[[], float] = lambda: 0.0,
) -> Participant:
    # Each participant gets its own ledger and log, the way separate processes do.
    root = f"{lock_file}.rw"
    return Participant(
        files,
        root,
        mode,
        stale_threshold=stale_threshold,
        clock=clock,
        ledger=Ledger(clock),
        log=GenerationLog(files, lock_file, root),
    )


def _committed(files: OsFiles, lock_file: str, root: str, writers: list[str | None]) -> GenerationLog:
    # One log that read the head before each commit, as a participant does, and so remembers the last one.
    files.prepare(root)
    log = GenerationLog(files, lock_file, root)
    for writer in writers:
        assert log.commit(Snapshot(generation=log.latest().generation + 1, writer=writer, readers=frozenset()))
    return log


def _limit_listings(mocker: MockerFixture, limit: int) -> None:
    # The storage module copies the limit at import, so both copies move together.
    for module in (protocol_mod, storage_mod):
        mocker.patch.object(module, "_MAX_LISTED_NAMES", limit)


def test_ledger_keeps_large_observations_with_bounded_memory() -> None:
    pytest.importorskip("tracemalloc")
    script = (
        "import tracemalloc\n"
        "from filelock._soft_rw._protocol import Ledger\n"
        "ledger = Ledger(lambda: 0.0)\n"
        "tracemalloc.start()\n"
        "baseline = tracemalloc.get_traced_memory()[0]\n"
        "for number in range(32):\n"
        "    ledger.observe(str(number), bytes((number,)) * (1 << 20))\n"
        "print(tracemalloc.get_traced_memory()[0] - baseline)\n"
    )
    assert int(subprocess.check_output([sys.executable, "-c", script], text=True)) < 4 << 20


def test_listdir_stops_one_name_past_the_limit(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(storage_mod, "_MAX_LISTED_NAMES", 2)
    files = OsFiles(str(tmp_path / "x.lock"))
    files.prepare(root := str(tmp_path / "x.lock.rw"))
    for number in range(5):
        Path(root, "holders", str(number)).touch()
    assert len(files.listdir(str(Path(root, "holders")))) == 3


@pytest.mark.requires_hard_links
def test_an_overfull_generation_list_collects_temporary_files(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    files.prepare(root)
    _limit_listings(mocker, 3)
    for number in range(3):
        Path(root, "gen", f".commit-{number:032x}").touch()
    clock = [0.0]
    reader = _participant(files, lock_file, "read", stale_threshold=10, clock=lambda: clock[0])
    reader.publish()
    with pytest.raises(SoftFileLockProtocolError, match="holds more than 3 names"):
        reader.advance()
    clock[0] = 10.0
    with pytest.raises(SoftFileLockProtocolError, match="holds more than 3 names"):
        reader.advance()
    assert not list(Path(root, "gen").glob(".commit-*"))
    assert reader.advance()


@pytest.mark.requires_hard_links
def test_heartbeat_collects_temporary_files_when_the_generation_list_is_overfull(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    clock = [0.0]
    reader = _participant(files, lock_file, "read", stale_threshold=10, clock=lambda: clock[0])
    reader.publish()
    assert reader.advance()
    _limit_listings(mocker, 3)
    temporary = Path(root, "gen", f".commit-{_FIRST}")
    temporary.touch()
    clock[0] = 5.0
    assert reader.heartbeat() == ("ok", None)
    clock[0] = 15.0
    assert reader.heartbeat() == ("ok", None)
    assert not temporary.exists()


@pytest.mark.requires_hard_links
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(OSError(EIO, "read failed"), id="io-error"),
        pytest.param(TreeReplacedError("tree replaced"), id="tree-replaced"),
    ],
)
def test_heartbeat_ignores_a_sweep_error_after_generation_list_overflow(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture, error: OSError | TreeReplacedError
) -> None:
    clock = [0.0]
    reader = _participant(files, lock_file, "read", stale_threshold=10, clock=lambda: clock[0])
    reader.publish()
    assert reader.advance()
    _limit_listings(mocker, 3)
    Path(root, "gen", f".commit-{_FIRST}").touch()
    holder = Path(root, "holders", reader.token)
    record = holder.read_bytes()
    clock[0] = 5.0
    mocker.patch.object(OsFiles, "listdir", autospec=True, side_effect=[files.listdir(str(Path(root, "gen"))), error])
    assert reader.heartbeat() == ("ok", None)
    assert holder.read_bytes() != record


def test_overfull_generation_sweep_forgets_missing_temporary_files(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    files.prepare(root)
    _limit_listings(mocker, 2)
    clock = [0.0]
    ledger = Ledger(lambda: clock[0])
    reader = Participant(
        files,
        root,
        "read",
        stale_threshold=10,
        clock=lambda: clock[0],
        ledger=ledger,
        log=GenerationLog(files, lock_file, root),
    )
    reader.publish()
    first = Path(root, "gen", f".commit-{_FIRST}")
    second = Path(root, "gen", f".commit-{_SECOND}")
    first.touch()
    second.touch()
    ledger.observe(_FIRST, b"member")
    with pytest.raises(SoftFileLockProtocolError, match="holds more than 2 names"):
        reader.advance()
    first.unlink()
    Path(root, "gen", f".commit-{reader.token}").touch()
    clock[0] = 5.0
    with pytest.raises(SoftFileLockProtocolError, match="holds more than 2 names"):
        reader.advance()
    assert (
        ledger.observe(f"temporary:{first.name}", b""),
        ledger.observe(f"temporary:{second.name}", b""),
        ledger.observe(_FIRST, b"member"),
    ) == (0.0, 5.0, 5.0)


@pytest.mark.requires_hard_links
def test_a_listing_removes_old_generations_a_batch_at_a_time(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    # Seventy commits leave gen/6 upward, and gen/6 is already outside the window a listing keeps.
    log = _committed(files, lock_file, root, [None] * 70)
    mocker.patch.object(protocol_mod, "_HOUSEKEEPING_BATCH", 2)
    for generation in range(1, 6):
        Path(root, "gen", f"{generation:020d}").touch()
    oldest: list[int] = []
    for _ in range(3):
        log.latest()
        oldest.append(min(int(entry.name) for entry in Path(root, "gen").iterdir() if entry.name.isdigit()))
    assert oldest == [3, 5, 7]


@pytest.mark.requires_hard_links
def test_compaction_leaves_more_survivors_than_a_batch_to_the_listing(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    # Walking down through every record below the window edge would take as long as whoever planted them chose, and
    # removing gen/6 alone would leave them below a hole.
    log = _committed(files, lock_file, root, [None] * 70)
    mocker.patch.object(protocol_mod, "_HOUSEKEEPING_BATCH", 2)
    for generation in (3, 4, 5):
        Path(root, "gen", f"{generation:020d}").touch()
    assert (
        log.commit(Snapshot(generation=71, writer=None, readers=frozenset())),
        sorted(int(entry.name) for entry in Path(root, "gen").iterdir() if entry.name.isdigit())[:4],
    ) == (True, [3, 4, 5, 6])


@pytest.mark.requires_hard_links
def test_the_sweep_collects_orphans_a_batch_at_a_time(
    lock_file: str, files: OsFiles, root: str, mocker: MockerFixture
) -> None:
    mocker.patch.object(protocol_mod, "_HOUSEKEEPING_BATCH", 2)
    clock = [0.0]
    real_listdir = OsFiles.listdir
    mocker.patch.object(
        OsFiles,
        "listdir",
        autospec=True,
        side_effect=lambda self, path: sorted(real_listdir(self, path), reverse=bool(int(clock[0] / 10) % 2)),
    )
    files.prepare(root)
    for number in range(5):
        Path(root, "holders", f"{number:032x}").touch()
        Path(root, "gen", f".commit-{number:032x}").touch()
    ledger = Ledger(lambda: clock[0])
    left: list[tuple[int, int]] = []
    for clock[0] in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        reader = Participant(
            files,
            root,
            "read",
            stale_threshold=10,
            clock=lambda: clock[0],
            ledger=ledger,
            log=GenerationLog(files, lock_file, root),
        )
        reader.publish()
        assert reader.advance()
        reader.leave()
        left.append((len(list(Path(root, "holders").iterdir())), len(list(Path(root, "gen").glob(".commit-*")))))
    assert left == [(5, 5), (5, 5), (5, 5), (3, 3), (1, 1), (0, 0)]
