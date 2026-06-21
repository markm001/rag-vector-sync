import hashlib
from pathlib import Path
from hashing.file_hasher import calculate_file_hash, build_metadata, find_changed_files

def test_calculate_file_hash_for_file(tmp_path: Path):
    path = tmp_path / "file1.txt"
    content = b"file content"
    path.write_bytes(content)

    expected_file_hash = hashlib.sha256(content).hexdigest()
    actual_file_hash = calculate_file_hash(path)

    assert expected_file_hash == actual_file_hash

def test_calculate_file_hash_for_large_file(tmp_path: Path):
    path = tmp_path / "file1.txt"
    content = b"a" * 10_000_0 # force multiple chunk reads
    path.write_bytes(content)

    expected_file_hash = hashlib.sha256(content).hexdigest()
    actual_file_hash = calculate_file_hash(path)

    assert expected_file_hash == actual_file_hash

def test_build_metadata(tmp_path: Path):
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"

    file1.write_bytes(b"content")
    file2.write_bytes(b"content")

    metadata = build_metadata([file1, file2])

    assert metadata[file1.name] == calculate_file_hash(file1)
    assert metadata[file2.name] == calculate_file_hash(file2)
    assert metadata.keys() == {"file1.txt", "file2.txt"}

def test_find_changed_files_no_changes(tmp_path: Path):
    file1 = tmp_path / "file1.txt"
    file1.write_bytes(b"content")

    files = [file1]

    meta = build_metadata(files)
    changed_files = find_changed_files(files,meta)

    assert changed_files == []


def test_find_changed_files_find_modified_file(tmp_path: Path):
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    file1.write_bytes(b"content")
    file2.write_bytes(b"content")

    files = [file1,file2]
    meta = build_metadata(files)

    file1.write_bytes(b"changed content")

    changed_files = find_changed_files(files, meta)

    assert changed_files == [file1]

def test_find_changed_files_find_new_file(tmp_path: Path):
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    file1.write_bytes(b"content")
    file2.write_bytes(b"content")

    files = [file1]
    meta = build_metadata(files)

    files.append(file2)

    changed_files = find_changed_files(files, meta)

    assert file2 in changed_files
    assert file1 not in changed_files

def test_find_changed_files_file_with_same_name_uses_same_metadata_key(tmp_path: Path):
    file1 = tmp_path / "a.txt"
    file2 = tmp_path / "a.txt"

    file1.write_bytes(b"A content")
    file2.write_bytes(b"B content")

    files = [file1, file2]
    metadata = build_metadata(files)

    assert len(metadata) == 1