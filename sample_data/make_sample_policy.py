"""Generate a realistic sample policy handbook PDF (with headings and a ruled table)
so the system can be demoed and evaluated without real company documents.

    python sample_data/make_sample_policy.py
"""
from pathlib import Path

import pymupdf as fitz

OUT = Path(__file__).with_name("acme_employee_policy_handbook.pdf")
W, H, M = 595, 842, 60  # A4, margin

CONTENT = [
    ("title", "Acme Corp Employee Policy Handbook"),
    ("p", "Version 3.2, effective 1 April 2026. This handbook applies to all full-time and part-time employees of Acme Corp in India. Contract staff are covered only where a clause says so explicitly."),
    ("h1", "1 Leave Policy"),
    ("h2", "1.1 Annual Leave"),
    ("p", "Employees are entitled to 18 days of paid annual leave per calendar year, accrued at 1.5 days per completed month of service. New joiners may avail annual leave only after completing their probation period of 3 months."),
    ("p", "A maximum of 10 unused days may be carried forward to the next calendar year. Carried-forward leave not used by 31 March lapses. Leave encashment is permitted only at the time of separation, up to 30 days."),
    ("h2", "1.2 Sick Leave"),
    ("p", "Employees receive 12 days of paid sick leave per calendar year. Sick leave cannot be carried forward. A medical certificate from a registered practitioner is required for sick leave exceeding 2 consecutive days."),
    ("h2", "1.3 Maternity Leave"),
    ("p", "Female employees who have worked for at least 80 days in the 12 months preceding the expected date of delivery are entitled to 26 weeks of paid maternity leave, of which up to 8 weeks may be taken before delivery. For a third child onwards, the entitlement is 12 weeks."),
    ("h2", "1.4 Paternity Leave"),
    ("p", "Male employees are entitled to 5 working days of paid paternity leave, to be availed within 3 months of the birth or adoption of a child. Contract staff are also eligible for paternity leave."),
    ("pagebreak", ""),
    ("h1", "2 Travel and Reimbursement"),
    ("h2", "2.1 Travel Approval"),
    ("p", "All business travel requires pre-approval from the reporting manager through the Travel Portal. Requests must be raised at least 7 days before departure for domestic travel and at least 21 days before departure for international travel."),
    ("h2", "2.2 Reimbursement Limits"),
    ("p", "Hotel and daily allowance limits depend on employee grade, as shown in the table below. Amounts are per night (hotel) and per day (allowance) and are inclusive of taxes."),
    ("table", [["Grade", "Hotel per night", "Daily allowance", "Air travel class"],
               ["G1 - G3", "Rs 4,000", "Rs 1,200", "Economy"],
               ["G4 - G5", "Rs 6,500", "Rs 1,800", "Economy"],
               ["G6 and above", "Rs 10,000", "Rs 2,500", "Business (flights over 6 hours)"]]),
    ("h2", "2.3 Claim Submission"),
    ("p", "Expense claims must be submitted within 30 days of returning from travel, with original receipts attached. Claims submitted after 60 days will not be reimbursed. Alcohol and personal entertainment expenses are never reimbursable."),
    ("pagebreak", ""),
    ("h1", "3 Remote Work"),
    ("h2", "3.1 Hybrid Arrangement"),
    ("p", "Employees may work from home for up to 2 days per week with the approval of their reporting manager. Employees in customer-facing roles must follow the schedule set by their client engagement."),
    ("h2", "3.2 Working from Abroad"),
    ("p", "Working remotely from outside India is not permitted, except with prior written approval from both HR and Legal. Approved remote work from abroad is limited to a maximum of 30 days per calendar year."),
    ("h1", "4 Information Security"),
    ("h2", "4.1 Passwords and Authentication"),
    ("p", "Passwords must be at least 12 characters long and must be changed every 90 days. Multi-factor authentication (MFA) is mandatory for email, VPN and all production systems."),
    ("h2", "4.2 Incident Reporting"),
    ("p", "Any suspected security incident, including phishing emails, lost laptops or unauthorised access, must be reported to security@acme.example within 24 hours of discovery."),
    ("h2", "4.3 Personal Devices"),
    ("p", "Personal devices may be used to access company email only after enrolment in the Mobile Device Management (MDM) system. Company data must never be stored on personal USB drives."),
    ("h1", "5 Code of Conduct"),
    ("h2", "5.1 Gifts and Hospitality"),
    ("p", "Employees must declare any gift or hospitality valued above Rs 5,000 to the Compliance team within 7 days of receipt. Cash gifts of any amount must be declined."),
    ("h2", "5.2 Disciplinary Action"),
    ("p", "Violations of this handbook may result in disciplinary action, ranging from a written warning to termination of employment, depending on the severity of the violation."),
]

STYLES = {"title": ("hebo", 20, 14), "h1": ("hebo", 15, 10), "h2": ("hebo", 12, 6), "p": ("helv", 10.5, 10)}


def wrap(text, font, size, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if fitz.get_text_length(trial, fontname=font, fontsize=size) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


# A second, newer document that deliberately disagrees with the handbook in a few places
# (WFH days, G4-G5 hotel limit, claim deadline, who approves working abroad) and agrees in others.
# Used to demo and test the policy conflict detector.
OUT_2 = Path(__file__).with_name("acme_travel_and_remote_work_guidelines_2026.pdf")
CONTENT_2 = [
    ("title", "Acme Travel and Remote Work Guidelines 2026"),
    ("p", "Issued by the Operations team on 15 June 2026. These guidelines describe day-to-day practice for travel bookings and remote working arrangements across Acme Corp India."),
    ("h1", "1 Remote Working"),
    ("h2", "1.1 Work From Home Days"),
    ("p", "Employees may work from home for up to 3 days per week. Approval from the reporting manager is not required for up to 3 days, but the team calendar must be updated in advance."),
    ("h2", "1.2 Remote Work Outside India"),
    ("p", "Employees may work remotely from outside India for up to 30 days per calendar year with prior approval from HR. Approval requests must be raised at least 14 days before travel."),
    ("h1", "2 Business Travel"),
    ("h2", "2.1 Booking and Approval"),
    ("p", "International travel must be approved by the reporting manager at least 21 days before departure. Domestic travel requires approval at least 7 days before departure. All bookings are made through the Travel Portal."),
    ("h2", "2.2 Hotel Entitlements"),
    ("p", "Hotel stays are reimbursed per night as per the employee's grade, inclusive of taxes."),
    ("table", [["Grade", "Hotel per night", "Daily allowance"],
               ["G1 - G3", "Rs 4,000", "Rs 1,200"],
               ["G4 - G5", "Rs 5,500", "Rs 1,800"],
               ["G6 and above", "Rs 10,000", "Rs 2,500"]]),
    ("h2", "2.3 Expense Claims"),
    ("p", "Travel expense claims must be submitted within 45 days of return, along with scanned copies of receipts. Claims submitted after 45 days require approval from the Finance Controller."),
    ("h1", "3 Security While Travelling"),
    ("h2", "3.1 Device Security"),
    ("p", "Multi-factor authentication (MFA) is mandatory for email and VPN access while travelling. Lost or stolen devices must be reported to security@acme.example within 24 hours."),
]


def main():
    build(CONTENT, OUT)
    build(CONTENT_2, OUT_2)


def build(content, out):
    doc = fitz.open()
    page = doc.new_page(width=W, height=H)
    y = M

    def ensure(space):
        nonlocal page, y
        if y + space > H - M:
            page = doc.new_page(width=W, height=H)
            y = M

    for kind, val in content:
        if kind == "pagebreak":
            page = doc.new_page(width=W, height=H)
            y = M
            continue
        if kind == "table":
            col_w = (W - 2 * M) / len(val[0])
            row_h = 22
            ensure(row_h * len(val) + 10)
            for r, row in enumerate(val):
                for c, cell in enumerate(row):
                    rect = fitz.Rect(M + c * col_w, y, M + (c + 1) * col_w, y + row_h)
                    page.draw_rect(rect, color=(0.4, 0.4, 0.4), width=0.7)
                    page.insert_text((rect.x0 + 4, rect.y0 + 14), cell,
                                     fontname="hebo" if r == 0 else "helv", fontsize=8.5)
                y += row_h
            y += 12
            continue
        font, size, gap = STYLES[kind]
        lines = wrap(val, font, size, W - 2 * M)
        ensure(len(lines) * size * 1.4 + gap)
        if kind in ("h1", "h2"):
            y += gap
        for line in lines:
            page.insert_text((M, y + size), line, fontname=font, fontsize=size)
            y += size * 1.4
        y += gap if kind in ("p", "title") else 2

    doc.save(out)
    print(f"Wrote {out} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
