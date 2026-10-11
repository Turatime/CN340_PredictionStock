"""
cnn/common/report.py: เขียนตารางผลลงใน README ระหว่าง marker อัตโนมัติ (รันใหม่ = ตัวเลขอัปเดตเอง ไม่ค้าง)
"""

import os

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def md_table(df, fmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, float) else str(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(path, body):
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    block = f"{START}\n{body.strip()}\n{END}"
    if START in text and END in text:
        text = text[:text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
