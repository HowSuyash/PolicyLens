"""Generate a sample Word (.docx) policy, to demo and test non-PDF ingestion.

    python sample_data/make_sample_docx.py

The document uses real Word heading styles, a bulleted list and a table, so it
exercises the Word -> HTML -> PDF conversion in app/convert.py end to end.
Acme Corp is fictional.
"""
from pathlib import Path

import docx

OUT = Path(__file__).with_name("acme_it_asset_and_data_protection_policy.docx")

CONTENT = [
    ("title", "Acme Corp IT Asset and Data Protection Policy"),
    ("p", "Version 1.4, effective 1 June 2026. This policy applies to all employees, interns and contract staff of Acme Corp in India who use company IT assets or handle company data."),
    ("h1", "1 Laptop and Asset Issue"),
    ("h2", "1.1 Eligibility"),
    ("p", "Every full-time employee is issued a company laptop on the first working day. Interns and contract staff are given a shared desktop instead, unless their manager raises an exception request with IT."),
    ("h2", "1.2 Standard Configurations"),
    ("p", "The standard configuration and replacement cycle for each asset type is shown below."),
    ("table", [["Asset", "Standard configuration", "Replacement cycle"],
               ["Laptop (engineering)", "32 GB RAM, 1 TB SSD", "Every 3 years"],
               ["Laptop (other roles)", "16 GB RAM, 512 GB SSD", "Every 4 years"],
               ["Mobile phone", "Company SIM, MDM enrolled", "Every 2 years"]]),
    ("h2", "1.3 Damage and Loss"),
    ("p", "Accidental damage is repaired at no cost to the employee. If damage is caused by negligence, the employee pays 25% of the repair cost, capped at Rs 15,000. A lost or stolen laptop must be reported to IT and to the police within 48 hours, and the FIR copy must be shared with IT."),
    ("h1", "2 Data Classification"),
    ("h2", "2.1 Classification Levels"),
    ("p", "All company information belongs to one of four levels:"),
    ("bullet", "Public: approved for release outside the company, such as the website and press releases."),
    ("bullet", "Internal: everyday business information, such as org charts and internal announcements."),
    ("bullet", "Confidential: customer contracts, pricing and unreleased financial results."),
    ("bullet", "Restricted: personal data of employees and customers, credentials and source code."),
    ("h2", "2.2 Handling Restricted Data"),
    ("p", "Restricted data must be encrypted at rest and in transit. It must never be sent to a personal email address or uploaded to a public AI tool. Printing restricted data requires written approval from the data owner."),
    ("h1", "3 Data Retention and Personal Data Requests"),
    ("h2", "3.1 Retention Periods"),
    ("p", "Employee records are retained for 8 years after the employee leaves. CCTV footage is retained for 90 days and then deleted automatically, unless it is needed for an open investigation."),
    ("h2", "3.2 Personal Data Requests"),
    ("p", "Requests from employees or customers to access, correct or erase their personal data, including requests under the Digital Personal Data Protection Act, 2023, are handled by the Data Protection Officer (dpo@acme.example). Acme commits to respond within 30 days of receiving the request."),
    ("h1", "4 Return of Assets"),
    ("h2", "4.1 On Separation"),
    ("p", "All company assets must be returned on or before the last working day. The cost of any asset that is not returned is recovered from the full and final settlement, at the depreciated value."),
]


def main():
    d = docx.Document()
    for kind, value in CONTENT:
        if kind == "title":
            d.add_heading(value, level=0)
        elif kind == "h1":
            d.add_heading(value, level=1)
        elif kind == "h2":
            d.add_heading(value, level=2)
        elif kind == "bullet":
            d.add_paragraph(value, style="List Bullet")
        elif kind == "table":
            t = d.add_table(rows=len(value), cols=len(value[0]))
            t.style = "Table Grid"
            for r, row in enumerate(value):
                for c, text in enumerate(row):
                    t.cell(r, c).text = text
        else:
            d.add_paragraph(value)
    d.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
