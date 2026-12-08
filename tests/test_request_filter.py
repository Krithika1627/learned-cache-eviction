from sim.trace_loader import load_trace
from sim.request_filter import filter_lookup_requests


def test_filter_lookup_requests(tmp_path):
    file_path = tmp_path / "small_trace.csv"

    file_path.write_text(
        "0,A,10,100,1,get,0\n"
        "1,B,10,200,1,add,100\n"
        "2,A,10,100,1,gets,0\n"
        "3,C,10,300,1,delete,0\n"
        "4,D,10,400,1,set,100\n"
    )

    records = load_trace(file_path)
    requests = filter_lookup_requests(records)

    assert requests == ["A", "A"]
