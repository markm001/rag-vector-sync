import pytest
from pathlib import Path
from unittest.mock import patch
from interactions.confirm_interactions import confirm


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("y", True),
        ("Y", True),
        ("n", False),
        ("yes", True),
        ("", False),
    ],
)
@patch("builtins.input")
def test_confirm_returns_expected_value(
    mock_input,
    answer,
    expected,
):
    mock_input.return_value = answer

    assert confirm([Path("file1.txt")]) is expected