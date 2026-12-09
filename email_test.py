
import os
import smtplib
from email.message import EmailMessage

sender = os.getenv("ALERT_EMAIL")
password = os.getenv("ALERT_EMAIL_PASSWORD")
receiver = os.getenv("MAINTENANCE_EMAIL")
smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")

if not sender or not password or not receiver:
    print("Email environment variables are missing.")
else:
    message = EmailMessage()
    message["Subject"] = "Predictive Maintenance - Test Email"
    message["From"] = sender
    message["To"] = receiver
    message.set_content(
        "Success! Your Predictive Maintenance email alert connection is working."
    )

    try:
        with smtplib.SMTP_SSL(smtp_server, 465, timeout=20) as smtp:
            smtp.login(sender, password)
            smtp.send_message(message)

        print("Test email sent successfully!")

    except Exception as e:
        print("Email test failed:", e)
