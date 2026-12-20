import textwrap

import pytest
from reportlab.pdfgen import canvas

PASSWORD = ("A passphrase should be at least 15 characters long. Long random passwords are stronger "
            "than short complex ones. Use a password manager to store a unique password for every account.")
PHISH = ("Phishing emails often create urgency and ask you to click a link. Report a suspicious message "
         "to your IT team and then delete it. Never open attachments from senders you do not know.")
MFA = ("Turn on multifactor authentication for email and banking. A code from an authenticator app "
       "protects your account even when a password is stolen. Text message codes are weaker than app codes.")
UPDATE = ("Install software updates as soon as they are available. Updates fix security holes that "
          "attackers actively exploit. Turn on automatic updates so you never forget.")


def make_pdf(path, pages):
    c = canvas.Canvas(str(path))
    for n, body in enumerate(pages, 1):
        c.drawString(72, 800, "Security Guide 2024")
        y = 740
        for line in body:
            c.drawString(72, y, line)
            y -= 16
        c.drawString(72, 40, f"Page {n}")
        c.showPage()
    c.save()


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    wrap = lambda t: textwrap.wrap(t, 85)
    make_pdf(d / "guide.pdf", [wrap(PASSWORD), wrap(PHISH), wrap(MFA), wrap(UPDATE)])
    (d / "tips.html").write_text(
        "<html><head><title>Online Tips</title><script>var secret=1;</script></head><body>"
        "<nav>Home About Contact</nav><h1>Public wifi</h1>"
        "<p>Avoid banking on public wifi. Use a VPN when you must connect to an open network.</p>"
        "<h2>Backups</h2><p>Keep a backup of important files on an external drive and test it regularly.</p>"
        "</body></html>")
    (d / "notes.txt").write_text("Social media privacy\n\nReview your privacy settings often. "
                                 "Limit who can see your posts and your location.")
    (d / "ignore.docx").write_text("not supported")
    return d
