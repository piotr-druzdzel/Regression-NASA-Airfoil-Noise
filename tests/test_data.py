from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from airfoil_noise import data

SAMPLE = (
    b"800\t0\t0.3048\t71.3\t0.00266337\t126.201\r\n"
    b"1000\t0\t0.3048\t71.3\t0.00266337\t125.201\r\n"
    b"1000\t4.8\t0.0254\t39.6\t0.000907475\t131.811\r\n"
)


class FakeResponse(io.BytesIO):
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def zipped(content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(data.MEMBER, content)
    return buffer.getvalue()


def test_fetch_downloads_verifies_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> FakeResponse:
        calls.append(url)
        return FakeResponse(zipped(SAMPLE))

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    checksum = data.sha256(SAMPLE)

    first = data.fetch(tmp_path, url="https://example.org/a.zip", checksum=checksum)
    second = data.fetch(tmp_path, url="https://example.org/a.zip", checksum=checksum)

    assert first == second == tmp_path / data.MEMBER
    assert first.read_bytes() == SAMPLE
    assert calls == ["https://example.org/a.zip"]  # the second call used the cache


def test_fetch_refuses_a_download_with_the_wrong_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: FakeResponse(zipped(SAMPLE)))

    with pytest.raises(ValueError, match="checksum"):
        data.fetch(tmp_path, checksum="0" * 64)
    assert not (tmp_path / data.MEMBER).exists()


def test_fetch_refuses_a_cached_file_that_was_changed(tmp_path: Path) -> None:
    (tmp_path / data.MEMBER).write_bytes(SAMPLE)

    with pytest.raises(ValueError, match="checksum"):
        data.fetch(tmp_path, checksum=data.sha256(SAMPLE + b"\n"))


def test_load_names_the_columns_and_configurations_group_one_spectrum(tmp_path: Path) -> None:
    path = tmp_path / data.MEMBER
    path.write_bytes(SAMPLE)

    frame = data.load(path)

    assert list(frame.columns) == data.COLUMNS
    assert frame["frequency"].tolist() == [800, 1000, 1000]
    assert data.configurations(frame).tolist() == [1, 1, 0]


def test_load_rejects_a_file_with_missing_values(tmp_path: Path) -> None:
    path = tmp_path / "broken.dat"
    path.write_text("800\t0\t0.3048\t71.3\t0.0026\n")

    with pytest.raises(ValueError, match="not the airfoil"):
        data.load(path)
