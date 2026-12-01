"""SmarkV looks at the user's newest screenshot by itself when asked."""

import os
import time

from smarkv.tools import screens


def test_knows_when_a_screenshot_is_meant():
    assert screens.wanted(["מה היה בצילום המסך האחרון שלי?"])
    assert screens.wanted(["what's in my last screenshot?"])
    assert screens.wanted(["תסתכל על הסקרינשוט"])
    assert screens.wanted(["מה היה בצילום המסך האחרון?", "תוכל פשוט לעשות את זה בעצמך?"]), "short follow-up"
    assert not screens.wanted(["מה בירת צרפת?"])
    assert not screens.wanted(["what's in my last screenshot?", "Now tell me about the history of France in detail please, "
                                                                "from the revolution to today"]), "a new topic"


def test_picks_the_newest_image(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_SCREENSHOTS", str(tmp_path))
    monkeypatch.setattr(screens, "folders", lambda: [tmp_path])
    old, new = tmp_path / "a.png", tmp_path / "b.png"
    old.write_bytes(b"\x89PNG old"); new.write_bytes(b"\x89PNG new")
    (tmp_path / "notes.txt").write_text("not an image")
    os.utime(old, (time.time() - 100, time.time() - 100))
    assert screens.latest() == new
    assert screens.data_url(new).startswith("data:image/png;base64,")
    os.utime(new, (time.time() - 90 * 86400,) * 2)
    os.utime(old, (time.time() - 90 * 86400,) * 2)
    assert screens.latest() is None, "nothing recent: don't show an old picture as 'the last screenshot'"


def test_chat_attaches_the_screenshot(monkeypatch, tmp_path):
    from test_chat_flow import FakeGov

    from smarkv.engine import chat
    from smarkv.models import catalog
    shot = tmp_path / "s.png"
    shot.write_bytes(b"\x89PNG data")
    monkeypatch.setattr(screens, "latest", lambda: shot)
    gov = FakeGov()
    gov.installed = lambda role: catalog.get("vision-4b") if role == "vision" else catalog.get("fast-4b")
    evs = list(chat.run(gov, [{"role": "user", "content": "מה יש בצילום המסך שלי?"}]))
    assert any(e["type"] == "screenshot" and e["name"] == "s.png" for e in evs)
    assert next(e for e in evs if e["type"] == "decision")["domain"] == "vision"
    last = gov.server.last_msgs[-1]["content"]
    assert isinstance(last, list) and last[1]["image_url"]["url"].startswith("data:image/png")


# --- any file the user mentions ------------------------------------------------------------------

def test_file_tools_find_and_open_only_the_users_files(tmp_path, monkeypatch):
    from smarkv.tools import files
    home = tmp_path / "yoad"
    (home / "Documents" / "school").mkdir(parents=True)
    (home / "AppData").mkdir()
    cv = home / "Documents" / "My CV 2026.md"
    cv.write_text("# Yoad\nExperience: building SmarkV.")
    (home / "Documents" / "school" / "biology summary.txt").write_text("Mitosis makes two identical cells.")
    (home / "AppData" / "cv-cache.md").write_text("hidden app data")
    pic = home / "Documents" / "diagram.png"
    pic.write_bytes(b"\x89PNG")
    outside = tmp_path / "other" / "secret.txt"
    outside.parent.mkdir(); outside.write_text("not yours")
    monkeypatch.setattr(files, "roots", lambda: [home])

    assert [f["name"] for f in files.find("cv")] == ["My CV 2026.md"], "app data is skipped"
    assert [f["name"] for f in files.find("", kind="image")] == ["diagram.png"]
    assert [f["name"] for f in files.find("summary", folder="school")] == ["biology summary.txt"]
    assert "building SmarkV" in files.open_path(str(cv))["text"]
    assert files.open_path(str(pic))["kind"] == "image"
    assert files.open_path(str(outside))["kind"] == "error", "only the user's own folders"
    assert files.open_path(str(home / "Documents" / ".." / ".." / "other" / "secret.txt"))["kind"] == "error"


def test_brain_opens_a_file_it_was_told_about(monkeypatch, tmp_path):
    """The model calls find_files then open_file; the text reaches it and the user sees what was opened."""
    from test_chat_flow import FakeGov

    from smarkv.engine import chat
    from smarkv.models import catalog
    from smarkv.tools import files
    home = tmp_path / "u"
    (home / "Downloads").mkdir(parents=True)
    (home / "Downloads" / "lease.txt").write_text("The rent is 5000 shekels a month.")
    monkeypatch.setattr(files, "roots", lambda: [home])
    gov = FakeGov()
    gov.installed = lambda role: catalog.get("brain-gemma4") if role == "brain" else None
    rounds = []

    def stream(msgs, *, thinking, max_tokens, temperature, top_p=0.95, seed=None, tools=None):
        rounds.append(([t["function"]["name"] for t in tools or []], msgs[-1]))
        n = len(rounds)
        if n == 1:
            yield {"type": "tool_call", "id": "a", "name": "find_files", "arguments": '{"name": "lease"}'}
        elif n == 2:
            path = msgs[-1]["content"].splitlines()[1].split("  (")[0]
            yield {"type": "tool_call", "id": "b", "name": "open_file", "arguments": json.dumps({"path": path})}
        else:
            yield {"type": "content", "text": "The rent is 5000 shekels."}
        yield {"type": "timings", "predicted_n": 5, "predicted_per_second": 20.0}
    import json
    gov.server.stream = stream
    evs = list(chat.run(gov, [{"role": "user", "content": "how much is the rent in my lease file?"}]))
    assert "find_files" in rounds[0][0] and "open_file" in rounds[0][0], "file tools offered"
    labels = [e["label"] for e in evs if e["type"] == "tool"]
    assert labels[0].startswith('Searched your files for "lease"') and labels[1] == "Read lease.txt"
    assert "5000 shekels a month" in rounds[2][1]["content"], "the file's text reached the model"


def test_list_folder_by_name_in_english_or_hebrew(tmp_path, monkeypatch):
    from smarkv.tools import files
    home = tmp_path / "u"
    (home / "Downloads" / "old").mkdir(parents=True)
    (home / "Downloads" / "a.pdf").write_bytes(b"%PDF")
    (home / "Downloads" / "b.txt").write_text("hi")
    monkeypatch.setattr(files, "roots", lambda: [home])
    r = files.list_folder("הורדות")
    assert r["folder"].endswith("Downloads")
    assert [i["name"] for i in r["items"]][0] == "old/", "folders first"
    assert {i["name"] for i in r["items"]} == {"old/", "a.pdf", "b.txt"}
    assert "error" in files.list_folder("/etc"), "only the user's own folders"
    assert "error" in files.list_folder("nothing-like-this")


def test_brain_tries_its_tools_instead_of_saying_no(monkeypatch, tmp_path):
    """Asked what's in a folder (no file words needed), the brain has the folder tool and uses it."""
    import json

    from test_chat_flow import FakeGov

    from smarkv.engine import chat
    from smarkv.models import catalog
    from smarkv.tools import files
    home = tmp_path / "u"
    (home / "Desktop").mkdir(parents=True)
    (home / "Desktop" / "plan.docx").write_bytes(b"x")
    monkeypatch.setattr(files, "roots", lambda: [home])
    gov = FakeGov()
    gov.installed = lambda role: catalog.get("brain-gemma4") if role == "brain" else None
    seen = []

    def stream(msgs, *, thinking, max_tokens, temperature, top_p=0.95, seed=None, tools=None):
        seen.append(([t["function"]["name"] for t in tools or []], msgs))
        if len(seen) == 1:
            yield {"type": "tool_call", "id": "a", "name": "list_folder", "arguments": json.dumps({"folder": "Desktop"})}
        else:
            yield {"type": "content", "text": "On your desktop: plan.docx"}
        yield {"type": "timings", "predicted_n": 3, "predicted_per_second": 20.0}
    gov.server.stream = stream
    evs = list(chat.run(gov, [{"role": "user", "content": "מה יש על השולחן?"}], level_choice="normal"))
    assert {"run_python", "list_folder", "find_files", "open_file"} <= set(seen[0][0]), "tools on every question"
    assert "Before you tell the user you can't" in seen[0][1][0]["content"], "the try-first rule"
    assert [e["label"] for e in evs if e["type"] == "tool"] == ["Looked inside Desktop: 1 item"]
    assert "plan.docx" in seen[1][1][-1]["content"], "the listing reached the model"


def test_windows_paths_and_new_folders(tmp_path, monkeypatch):
    from smarkv.tools import files
    if files.Path("/mnt/c").is_dir():
        assert files.from_windows(r"C:\Users\yoad\Desktop\x") == "/mnt/c/Users/yoad/Desktop/x"
        assert files.from_windows("C:/Users/yoad/Desktop") == "/mnt/c/Users/yoad/Desktop"
    home = tmp_path / "u"
    (home / "Desktop" / "brand-new").mkdir(parents=True)
    (home / "Desktop" / "brand-new" / "list.txt").write_text("milk")
    monkeypatch.setattr(files, "roots", lambda: [home])
    monkeypatch.setattr(files.INDEX, "entries", {})
    assert files.list_folder("brand-new")["folder"].endswith("brand-new"), "found live, not only in the index"
    assert [f["name"] for f in files.find("brand new")] == ["list.txt"], "folder names match too"


def test_raw_tool_markup_is_never_shown():
    from smarkv.engine import chat
    from smarkv.engine.effort import LEVELS

    class S:
        def stream(self, msgs, **kw):
            for piece in ["<|tool", "_call>call:list_folder{folder:x}", "<tool_call|>"]:
                yield {"type": "content", "text": piece}
    text = "".join(e["text"] for e in chat._stream_tools(S(), [{"role": "user", "content": "q"}], LEVELS["normal"], [])
                   if e["type"] == "content")
    assert "<|tool_call>" not in text and "couldn't finish" in text

    class T:
        def stream(self, msgs, **kw):
            for piece in ["<", "b>Bold</b> answer"]:
                yield {"type": "content", "text": piece}
    text = "".join(e["text"] for e in chat._stream_tools(T(), [{"role": "user", "content": "q"}], LEVELS["normal"], [])
                   if e["type"] == "content")
    assert text == "<b>Bold</b> answer", "text that only starts with < is shown in full"
