from __future__ import annotations

def draft_document(template: str, data: dict) -> dict:
    lines = [f"Template: {template}", ""]
    for k, v in data.items():
        lines.append(f"- {k}: {v}")
    return {
        "template": template,
        "content": "\n".join(lines),
        "status": "draft_created",
    }
