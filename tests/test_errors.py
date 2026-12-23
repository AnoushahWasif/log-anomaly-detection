import pytest

from logad.errors import RECEIVED, ErrorsError, _template


def test_the_received_template_must_be_there_once() -> None:
    assert _template({3: RECEIVED, 4: "other"}, RECEIVED) == 3
    with pytest.raises(ErrorsError, match="found 0"):
        _template({4: "other"}, RECEIVED)
    with pytest.raises(ErrorsError, match="found 2"):
        _template({3: RECEIVED, 7: RECEIVED}, RECEIVED)
