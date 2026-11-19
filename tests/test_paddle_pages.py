from layoutbench.tools import paddle_pages
from layoutbench.tools.paddle_worker import scale


def test_scale_to_thousandths():
    assert scale([0, 50, 100, 200], 200, 400) == [0.0, 125.0, 500.0, 500.0]


def test_boxes_from_a_worker_record():
    rec = {"regions": [{"label": "text", "conf": 0.9, "box": [1, 2, 3, 4]}],
           "blocks": [{"label": "paragraph_title", "box": [5, 6, 7, 8], "content": "1 Intro"}],
           "lines": [{"box": [9, 10, 11, 12], "text": "1 Intro", "conf": 0.99}]}
    out = paddle_pages.boxes(rec)
    assert out["region"] == [[1, 2, 3, 4]] and out["block"] == [[5, 6, 7, 8]] and out["line"] == [[9, 10, 11, 12]]
    assert out["_regions"] == [{"label": "paragraph_title", "conf": None, "box": [5, 6, 7, 8]}]
    assert out["_content"] == ["1 Intro"]


def test_vl_records_have_no_lines():
    assert "line" not in paddle_pages.boxes({"regions": [], "blocks": []})


def test_a_given_server_is_used_as_is(monkeypatch):
    from layoutbench.tools import vllm_server
    monkeypatch.setenv("PADDLE_VL_SERVER", "http://example:1/v1")
    with vllm_server.serving() as url:
        assert url == "http://example:1/v1"
    monkeypatch.setenv("PADDLE_VL_SERVER", "in-process")
    with vllm_server.serving() as url:
        assert url is None


def test_a_run_needs_the_servers_share_of_the_card_plus_the_client():
    from layoutbench.tools import vllm_server
    assert vllm_server.room(16380 // 2 + vllm_server.CLIENT_MIB, 16380)
    assert not vllm_server.room(2508, 16380)
