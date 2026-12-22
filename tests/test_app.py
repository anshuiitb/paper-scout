"""Drives the real page through both approval steps, with the network and models replaced."""

from streamlit.testing.v1 import AppTest

from paperscout import graph
from tests.test_graph import offline, paper  # noqa: F401  (offline is an automatic fixture)


def press(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def test_question_to_answer():
    app = AppTest.from_file("../app.py", default_timeout=20).run()
    app.text_area[0].set_value("How do reflection tokens work?")
    press(app, "Find papers")
    assert app.subheader[0].value == "Check the plan"
    press(app, "Search for papers")
    assert app.subheader[0].value == "Choose what to read"
    press(app, "Read these papers")
    assert not app.exception
    assert any("[\\[1\\]](#passage-1)" in m.value for m in app.markdown)
    press(app, "New question")
    assert app.title[0].value == "Ask the literature."


def test_empty_question_and_example_button():
    app = AppTest.from_file("../app.py", default_timeout=20).run()
    press(app, "Find papers")
    assert app.error[0].value == "Enter a question first."
    app.button[1].click().run()
    assert app.text_area[0].value == app.button[1].label


def test_no_papers(monkeypatch):
    monkeypatch.setattr(graph, "search_papers", lambda qs: ([], []))
    app = AppTest.from_file("../app.py", default_timeout=20).run()
    app.text_area[0].set_value("reflection tokens")
    app.checkbox[0].check()
    press(app, "Find papers")
    assert "No papers matched" in app.warning[0].value
