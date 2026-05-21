"""SMTP 邮件发送工具：用于投递新闻摘要内容。"""

from __future__ import annotations

import smtplib
from pathlib import Path
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText



def send_email_smtp(
    *,
    host: str,
    port: int,
    username: str,
    password: str,
    from_addr: str,
    to_addr: str,
    subject: str,
    body: str,
    use_tls: bool = True,
    attachment_path: str | None = None,
) -> None:
    msg = MIMEMultipart()
    msg.attach(MIMEText(body, "plain", "utf-8"))

    if attachment_path:
        attachment = Path(attachment_path).expanduser().resolve()
        with attachment.open("rb") as f:
            part = MIMEApplication(f.read(), Name=attachment.name)
        part["Content-Disposition"] = f'attachment; filename="{attachment.name}"'
        msg.attach(part)

    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr

    with smtplib.SMTP(host, port, timeout=30) as server:
        if use_tls:
            server.starttls()
        if username:
            server.login(username, password)
        server.sendmail(from_addr, [to_addr], msg.as_string())
