import json
import re

import pytest

from fastest_answer import viewer
from fastest_answer.clock import run_virtual
from fastest_answer.models import ScriptedModel
from fastest_answer.runner import batch, read_runs


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "runs.jsonl"
    run_virtual(batch(ScriptedModel(), path, n_maps=3, log=lambda *_: None))
    return read_runs(path)


def embedded(page):
    return json.loads(re.search(r"^const D = (.*);$", page, re.M).group(1))


def test_page_embeds_every_complete_race(runs):
    data = embedded(viewer.build(runs + [{**runs[0], "rep": 1}]))  # rep 1 has one arm only
    assert len(data["runs"]) == 12 == data["report"]["races"]
    assert {str(r["map"]) for r in data["runs"]} == set(data["maps"])


def test_page_makes_no_network_request(runs):
    page = viewer.build(runs)
    assert "default-src 'none'" in page
    assert set(re.findall(r"https?://[^\"'\s]+", page)) == {"http://www.w3.org/2000/svg"}
    assert not re.search(r"<(?:link|img|iframe)|\ssrc=|fetch\(|XMLHttpRequest|WebSocket", page)


def test_data_cannot_close_the_script_tag(runs):
    page = viewer.build([{**r, "trace": "</script><b>"} for r in runs])
    assert page.count("</script>") == 1
    assert embedded(page)["runs"][0]["trace"] == "</script><b>"
