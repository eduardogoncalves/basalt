"""A multipart/form-data body (RFC 7578), as the OpenAI clients send an image edit or a video's first frame."""
from __future__ import annotations

import base64
from email.message import Message


def parse_form(content_type: str, body: bytes) -> dict:
    """The form's fields: a plain one is a string, a file its content in base64. A name given more than once, or
    written `name[]`, is a list. ValueError for a body that is not a whole form."""
    head = Message()
    head["Content-Type"] = content_type
    boundary = head.get_param("boundary")
    if not isinstance(boundary, str) or not boundary:
        raise ValueError("the multipart form names no boundary")
    mark = b"\r\n--" + boundary.encode("latin-1", "replace")
    parts = (b"\r\n" + body).split(mark)
    if len(parts) < 2 or not parts[-1].startswith(b"--"):
        raise ValueError("the multipart form is incomplete")
    out: dict = {}
    for part in parts[1:-1]:
        header, blank, content = part.partition(b"\r\n\r\n")
        fields = Message()
        for line in header.decode("utf-8", "replace").split("\r\n"):
            key, colon, value = line.partition(":")
            if colon:
                fields[key.strip()] = value.strip()
        name = fields.get_param("name", header="Content-Disposition")
        if not blank or not isinstance(name, str) or not name:
            raise ValueError("a part of the multipart form has no name")
        is_file = fields.get_param("filename", header="Content-Disposition") is not None
        value = base64.b64encode(content).decode() if is_file else content.decode("utf-8", "replace")
        if name.endswith("[]"):
            out.setdefault(name[:-2], [])
            name = name[:-2]
        if name not in out:
            out[name] = value
        elif isinstance(out[name], list):
            out[name].append(value)
        else:
            out[name] = [out[name], value]
    return out
