
from sim.trace_loader import load_trace


def test_load_valid_trace(tmp_path):
    trace = tmp_path / "sample.csv"

    trace.write_text(
        "1,A,5,100,1,get,0\n"
        "2,B,5,200,2,get,0\n"
        "3,C,5,50,3,set,60\n"
    )

    requests = load_trace(trace)

    assert len(requests) == 3
    assert requests[0] == (1, "A", 5, 100, 1, "get", 0)
    assert requests[1][1] == "B"


def test_skip_invalid_records(tmp_path):
    trace = tmp_path / "sample.csv"

    trace.write_text(
        "1,A,5,100,1,get,0\n"
        "\n"
        "invalid line\n"
        "2,B,5,200,2,get,0\n"
    )

    requests = load_trace(trace)

    assert len(requests) == 2


def test_max_requests(tmp_path):
    trace = tmp_path / "sample.csv"

    trace.write_text(
        "1,A,5,100,1,get,0\n"
        "2,B,5,200,2,get,0\n"
        "3,C,5,50,3,get,0\n"
    )

    requests = load_trace(trace, max_requests=2)

    assert len(requests) == 2
