# Knowledge base

The knowledge base is six public documents about everyday cybersecurity. Put them in `data/raw/`
(the folder is git-ignored, so the files are not uploaded). Accepted formats: `.pdf`, `.html`, `.txt`, `.md`.

| # | Document | Publisher | Where to get it |
|---|---|---|---|
| 1 | Phishing Guidance: Stopping the Attack Cycle at Phase One | CISA, NSA, FBI, MS-ISAC | https://media.defense.gov/2023/Oct/18/2003322402/-1/-1/1/CSI-PHISHING-GUIDANCE.PDF |
| 2 | NIST SP 800-63B-4, Authentication and Authenticator Management | NIST | https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63B-4.pdf |
| 3 | Cybersecurity 101 tip sheet (2022) | CISA | https://www.cisa.gov/sites/default/files/publications/cybersecurity_101_tip_sheet_2022_092022.pdf |
| 4 | Top Cybersecurity Best Practices (Basic) | CISA | https://cisa.gov/sites/default/files/2024-12/Top-Cybersecurity-Best-Practices-Basic-Final-508.pdf |
| 5 | Phishing and Spoofing tip sheet (2022) | CISA | https://www.cisa.gov/sites/default/files/publications/phishing_and_spoofing_tip_sheet_2022_092022.pdf |
| 6 | Creating Passwords guide (Cybersecurity Awareness Month 2020) | CISA | https://cisa.gov/sites/default/files/publications/NCSAM_CreatingPasswords_2020.pdf |

These are publications of US government agencies. Check each document's own notice before reusing it.
The exact files used for the reported results are listed with their SHA-256 hashes in
`results/*/evaluation.json`, so you can confirm that you are using the same versions.

Documents change over time. If your copies differ from the ones used for the evaluation, the numbers
in the README may differ too, and some evidence phrases in `eval/questions_*.json` may no longer match.
