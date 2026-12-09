
import os
import requests

def send_maintenance_alert(probability, risk, recommendation):

    api_key = os.getenv("RESEND_API_KEY")
    receiver = os.getenv("MAINTENANCE_EMAIL")
    sender = os.getenv("RESEND_FROM_EMAIL", "onboarding@resend.dev")

    if not api_key or not receiver:
        raise ValueError("Resend environment variables are missing.")

    response = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "from": sender,
            "to": [receiver],
            "subject": f"Machine Maintenance Alert - {risk}",
            "text": f"""
PREDICTIVE MAINTENANCE AI

Failure Probability: {probability:.2f}%
Maintenance Risk: {risk}

Recommendation:
{recommendation}

Please inspect the machine.
"""
        },
        timeout=20
    )

    response.raise_for_status()
    return response.json()
