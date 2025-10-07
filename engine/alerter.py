# engine/alerter.py
from typing import Dict, List, Optional
import smtplib
from email.message import EmailMessage
import time
import os

# Twilio
try:
    from twilio.rest import Client as TwilioClient
except Exception:
    TwilioClient = None

class Alerter:
    def __init__(self, config: Dict, dry_run: bool = True):
        self.cfg = config.get("notifiers", {})
        self.dry_run = dry_run

    def send_email(self, subject: str, body: str, attachments: Optional[List[str]] = None) -> bool:
        email_cfg = self.cfg.get("email")
        if not email_cfg:
            print("No email config")
            return False
        if self.dry_run:
            print(f"[DRY-RUN] Email subject={subject}, body={body[:120]}")
            return True
        msg = EmailMessage()
        msg["From"] = email_cfg["from"]
        msg["To"] = ", ".join(email_cfg.get("to", []))
        msg["Subject"] = subject
        msg.set_content(body)
        # attachments optional
        try:
            with smtplib.SMTP(email_cfg["smtp_host"], int(email_cfg.get("smtp_port",587))) as s:
                s.starttls()
                s.login(email_cfg["smtp_user"], email_cfg["smtp_pass"])
                s.send_message(msg)
            return True
        except Exception as e:
            print("Email send failed:", e)
            return False

    def send_sms(self, body: str) -> bool:
        tw = self.cfg.get("twilio")
        if not tw:
            print("No twilio config")
            return False
        if self.dry_run:
            print(f"[DRY-RUN] SMS to {tw.get('to')}: {body}")
            return True
        if TwilioClient is None:
            print("twilio not installed")
            return False
        try:
            client = TwilioClient(tw["account_sid"], tw["auth_token"])
            for to in tw.get("to", []):
                client.messages.create(from_=tw["from"], to=to, body=body)
            return True
        except Exception as e:
            print("Twilio send failed:", e)
            return False

    def fire(self, event: Dict, clip_path: Optional[str] = None) -> bool:
        """
        event: {"class":..., "conf":..., "ts":..., "xyxy":...}
        """
        subject = f"Harpy-Eagle ALERT: {event['class']} @ {time.ctime(event['ts'])}"
        body = f"Detected {event['class']} (conf={event['conf']:.2f}) at {time.ctime(event['ts'])}\n"
        if clip_path:
            body += f"Clip: {clip_path}\n"
        # send both
        ok_email = self.send_email(subject, body)
        ok_sms = self.send_sms(subject + " " + body)
        return ok_email or ok_sms
