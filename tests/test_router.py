from bot.router import route

BOT = "UBOT"
NOAH = "CNOAH"


def r(event, etype, **kw):
    return route(event, etype, bot_user_id=BOT, noah_channel_id=NOAH, **kw)


def msg(channel=NOAH, ts="100.1", thread_ts=None, text="hi", user="U1", **extra):
    e = {"channel": channel, "ts": ts, "text": text, "user": user, **extra}
    if thread_ts:
        e["thread_ts"] = thread_ts
    return e


# ---- #noah-bot channel

def test_noah_channel_top_level_message_starts_thread():
    d = r(msg(), "message")
    assert d.respond and d.kind == "noah_channel"
    assert d.thread_ts == "100.1" and d.is_new_thread
    assert not d.include_background


def test_noah_channel_reply_continues_without_mention():
    d = r(msg(ts="200.2", thread_ts="100.1"), "message")
    assert d.respond and d.thread_ts == "100.1" and not d.is_new_thread


def test_noah_channel_app_mention_is_ignored_to_avoid_double_answer():
    d = r(msg(text=f"<@{BOT}> hi"), "app_mention")
    assert not d.respond


# ---- other channels

def test_other_channel_plain_message_ignored():
    assert not r(msg(channel="CGEN"), "message").respond


def test_other_channel_message_event_with_mention_ignored_handled_by_app_mention():
    assert not r(msg(channel="CGEN", text=f"<@{BOT}> thoughts?"), "message").respond


def test_other_channel_top_level_mention_starts_thread_with_background():
    d = r(msg(channel="CGEN", text=f"<@{BOT}> thoughts?"), "app_mention")
    assert d.respond and d.kind == "mention"
    assert d.thread_ts == "100.1" and d.is_new_thread and d.include_background


def test_other_channel_thread_reply_with_mention_continues():
    d = r(msg(channel="CGEN", ts="300.3", thread_ts="100.1", text=f"<@{BOT}> and?"), "app_mention")
    assert d.respond and d.thread_ts == "100.1"
    assert not d.is_new_thread and not d.include_background


# ---- DMs

def test_dm_message_answers():
    d = r(msg(channel="D123", channel_type="im"), "message")
    assert d.respond and d.kind == "dm"


def test_dm_thread_reply_answers():
    d = r(msg(channel="D123", channel_type="im", ts="2.0", thread_ts="1.0"), "message")
    assert d.respond and d.thread_ts == "1.0"


# ---- ignores

def test_ignores_own_messages_and_other_bots():
    assert not r(msg(user=BOT), "message").respond
    assert not r(msg(bot_id="B999"), "message").respond
    assert not r(msg(subtype="bot_message"), "message").respond


def test_ignores_edits_deletes_and_joins():
    for st in ("message_changed", "message_deleted", "channel_join"):
        assert not r(msg(subtype=st), "message").respond, st


def test_allows_file_share_and_thread_broadcast():
    assert r(msg(subtype="file_share"), "message").respond
    assert r(msg(subtype="thread_broadcast", ts="2.0", thread_ts="1.0"), "message").respond


def test_other_workspace_ignored():
    d = r(msg(), "message", team_id="TOTHER", allowed_team_id="TCLUB")
    assert not d.respond
    assert r(msg(), "message", team_id="TCLUB", allowed_team_id="TCLUB").respond
