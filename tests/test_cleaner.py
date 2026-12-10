from bot.cleaner import clean_messages, clean_text

BOT = "UBOT"
NAMES = {"U1": "alex", "U2": "sam"}


def name_for(uid):
    return NAMES.get(uid, uid)


def test_markup_conversion():
    raw = (
        f"<@{BOT}> hey <@U2>, see <#C1|general> and <https://x.com/a|the deck> "
        "or <https://y.com> <!here> &lt;3 &amp; more <mailto:a@b.com|a@b.com>"
    )
    out = clean_text(raw, name_for, BOT)
    assert out == (
        "hey @sam, see #general and the deck (https://x.com/a) or https://y.com "
        "@here <3 & more a@b.com (mailto:a@b.com)"
    )


def test_channel_without_label_and_subteam():
    assert clean_text("<#C123> <!subteam^S1|@founders>", name_for) == "#C123 @founders"


def test_noise_is_dropped_and_roles_assigned():
    msgs = [
        {"ts": "1", "user": "U1", "text": f"<@{BOT}> review this?"},
        {"ts": "2", "user": "U2", "subtype": "channel_join", "text": "<@U2> has joined"},
        {"ts": "3", "user": "U2", "text": ":fire: :100:"},
        {"ts": "4", "bot_id": "BOTHER", "subtype": "bot_message", "text": "deploy done"},
        {"ts": "5", "user": BOT, "bot_id": "BME", "text": "*Top concern*: market"},
        {"ts": "6", "user": "U1", "text": ""},
        {"ts": "7", "user": "U1", "text": "what about slide 3?"},
    ]
    turns = clean_messages(msgs, bot_user_id=BOT, name_for=name_for, bot_id="BME")
    assert [(t.ts, t.role) for t in turns] == [("1", "user"), ("5", "assistant"), ("7", "user")]
    assert turns[0].text == "review this?" and turns[0].author == "alex"
    assert turns[1].author == ""


def test_emoji_only_message_with_file_is_kept():
    msgs = [{
        "ts": "1", "user": "U1", "text": ":eyes:",
        "files": [{"id": "F1", "name": "deck.pdf", "mimetype": "application/pdf",
                   "url_private_download": "https://files/deck.pdf"}],
    }]
    [t] = clean_messages(msgs, bot_user_id=BOT, name_for=name_for)
    assert t.files[0].name == "deck.pdf"


def test_file_only_message_kept_with_empty_text():
    msgs = [{"ts": "1", "user": "U1", "text": "",
             "files": [{"id": "F1", "name": "memo.pdf", "url_private": "https://f"}]}]
    [t] = clean_messages(msgs, bot_user_id=BOT, name_for=name_for)
    assert t.text == "" and t.files[0].id == "F1"
