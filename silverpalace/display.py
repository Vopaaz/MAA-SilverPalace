import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


_MODE_KEYS = ("FullscreenMode", "LastConfirmedFullscreenMode", "PreferredFullscreenMode")
_ENGINE_SECTION = re.compile(
    r"^\ufeff?[ \t]*\[/Script/Engine\.GameUserSettings\][ \t]*"
    r"(?P<newline>\r?\n|\Z)(?P<body>.*?)(?=^[ \t]*\[|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_MODE_LINE = re.compile(r"[ \t]*\w+[ \t]*=[ \t]*(?P<mode>[012])[ \t]*(?:[;#].*)?")


def _set_mode(body: str, key: str, newline: str) -> str:
    fields = list(re.finditer(rf"^[ \t]*{key}\b[^\r\n]*", body, re.IGNORECASE | re.MULTILINE))
    if not fields:
        return f"{key}=1{newline}{body}"
    if len(fields) > 1:
        raise ValueError(f"游戏配置中的 {key} 重复")
    field = fields[0]
    parsed = _MODE_LINE.fullmatch(field.group())
    if not parsed:
        raise ValueError(f"游戏配置中的 {key} 无效")
    position = field.start() + parsed.start("mode")
    return body[:position] + "1" + body[position + 1:]


def _enable_fullscreen(contents: str) -> str:
    sections = list(_ENGINE_SECTION.finditer(contents))
    if len(sections) != 1 or not sections[0]["newline"] or "\0" in contents:
        raise ValueError("游戏配置中的 GameUserSettings 节缺失、重复或无效")
    section = sections[0]
    body = section["body"]
    for key in reversed(_MODE_KEYS):
        body = _set_mode(body, key, section["newline"])
    start, end = section.span("body")
    return contents[:start] + body + contents[end:]


def _write_atomically(path: Path, data: bytes) -> None:
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def set_fullscreen(settings_path: Path) -> None:
    contents = settings_path.read_bytes().decode("utf-8")
    updated = _enable_fullscreen(contents)
    if updated != contents:
        _write_atomically(settings_path, updated.encode("utf-8"))
