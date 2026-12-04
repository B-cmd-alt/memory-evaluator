"""The `claude -p` shim's reading of tool calls (docs/ERRATA.md item 10)."""
import json

from tools.openai_shim import _parse_tool_calls


def _calls(text):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in _parse_tool_calls(text) or []]


VIEW = ("memory", {"command": "view", "path": "/memories"})


def test_plain_json_protocol():
    assert _calls('{"tool_calls":[{"name":"memory","arguments":{"command":"view","path":"/memories"}}]}') == [VIEW]


def test_json_after_a_stray_tag():
    for prefix in ("<invoke_tool_call>\n", "<invoke:memory>\n", "_tool_calls\n", "```json\n"):
        assert _calls(prefix + '{"tool_calls":[{"name":"memory","arguments":{"command":"view","path":"/memories"}}]}\n</invoke_tool_call>') == [VIEW]


def test_only_the_first_json_object_counts():
    one = '{"tool_calls":[{"name":"memory","arguments":{"command":"view","path":"/memories"}}]}'
    assert _calls(one + "\nCommand executed: view\n(no entries)\n" + one.replace("view", "delete")) == [VIEW]


def test_xml_invoke_blocks():
    text = ('<invoke name="memory">\n<parameter name="command">view</parameter>\n<parameter name="path">/memories</parameter>\n</invoke>\n'
            '<invoke name="memory">\n<parameter name="command">create</parameter>\n<parameter name="path">/memories/a.md</parameter>\n'
            '<parameter name="file_text">line 1\nline 2</parameter>\n</invoke>')
    assert _calls(text) == [VIEW, ("memory", {"command": "create", "path": "/memories/a.md", "file_text": "line 1\nline 2"})]


def test_xml_stops_at_invented_results():
    block = '<invoke name="memory">\n<parameter name="command">view</parameter>\n<parameter name="path">/memories</parameter>\n</invoke>'
    assert _calls(block + "\n\nCommand executed: view\n(no entries)\n\n" + block.replace("view", "delete")) == [VIEW]


def test_a_final_answer_is_not_a_call():
    assert _parse_tool_calls("Rosa Alvarez is based in Dublin (noted 2025-05-12).") is None
    assert _parse_tool_calls('{"tool_calls": "oops"}') is None


def test_junk_replies_are_flagged_for_a_re_ask():
    from tools.openai_shim import _TC_LIKE
    junk = ["_placeholder\n\n_placeholder", "_calls_placeholder", "_call\n\n_call\n\n_call", "", "  \n",
            "<invoke_replace>\n</invoke_replace>", 'name="memory" arguments {"command": "view"}',
            "<reasoning_effort>8</reasoning_effort>", '<invoke_tool_placeholder>\n</invoke_tool_placeholder>']
    for t in junk:
        assert _TC_LIKE.search(t), t
    fine = ["DONE", "Valentina Greco is based in Lisbon (noted 2025-05-06).",
            "I don't have enough information to answer this question.", "Filed. DONE", "The role is _not_ recorded."]
    for t in fine:
        assert not _TC_LIKE.search(t), t
