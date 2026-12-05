"""The reference-guard variant of the memory tool: create and rename must not overwrite; the protocol text is prepended."""
from src.systems.anthropic_memory_tool import MemoryToolAdapter, MemoryToolRefAdapter, _PROTOCOL


def _mk(cls):
    a = cls.__new__(cls)
    MemoryToolAdapter._on_reset(a)
    return a


def test_registered_adapter_overwrites_on_create():
    a = _mk(MemoryToolAdapter)
    a._exec({"command": "create", "path": "/memories/index.md", "file_text": "one"})
    assert a._exec({"command": "create", "path": "/memories/index.md", "file_text": "two"}) == "created"
    assert a.snapshot()["index.md"] == "two"


def test_ref_adapter_refuses_to_overwrite():
    a = _mk(MemoryToolRefAdapter)
    assert a._exec({"command": "create", "path": "/memories/index.md", "file_text": "one"}) == "created"
    assert a._exec({"command": "create", "path": "/memories/index.md", "file_text": "two"}) == "Error: File /memories/index.md already exists"
    a._exec({"command": "create", "path": "/memories/b.md", "file_text": "b"})
    assert a._exec({"command": "rename", "old_path": "/memories/b.md", "new_path": "/memories/index.md"}).startswith("Error: The destination")
    assert a.snapshot() == {"index.md": "one", "b.md": "b"}
    assert a._exec({"command": "str_replace", "path": "/memories/index.md", "old_str": "one", "new_str": "1"}) == "replaced"


def test_ref_adapter_prepends_protocol():
    seen = {}

    class LLM:
        def chat(self, *_a, messages=None, **_k):
            seen["system"] = messages[0]["content"]
            return type("M", (), {"tool_calls": None, "content": "DONE"})()
    a = _mk(MemoryToolRefAdapter); a.llm = LLM()
    assert a._loop("SYS", "user", 2) == "DONE"
    assert seen["system"] == _PROTOCOL + "SYS" and seen["system"].startswith("IMPORTANT: ALWAYS VIEW YOUR MEMORY DIRECTORY")
