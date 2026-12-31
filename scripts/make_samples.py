"""Generate the fictional sample documents in ``samples/``.

The facts in these files are the ground truth for ``evaluation/dataset.json``.
Run:  python scripts/make_samples.py     (needs: reportlab, python-docx)
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "samples"

HANDBOOK = [
    ("Northwind Labs Employee Handbook", [
        "Northwind Labs was founded in 2014 and builds analytics software for retailers. "
        "The company has about 420 employees and offices in Austin (headquarters), Dublin and Singapore.",
        "This handbook explains the policies that apply to every employee. If a local law gives you "
        "stronger rights than this handbook, the law applies.",
    ]),
    ("Leave Policy", [
        "Full-time employees receive 25 days of paid annual leave per calendar year. "
        "Up to 5 unused days may be carried over into the following year; any additional days expire on 31 March.",
        "Sick leave is 10 days per year. A doctor's note is required only for absences longer than 2 consecutive days.",
        "Parental leave is 16 weeks for the primary caregiver and 6 weeks for the secondary caregiver, both fully paid.",
        "Leave requests longer than 3 days must be submitted at least 2 weeks in advance to your manager. "
        "The company observes 12 public holidays per year.",
    ]),
    ("Remote and Hybrid Work", [
        "Northwind Labs follows a hybrid model: employees work from the office 3 days per week, on Tuesday, "
        "Wednesday and Thursday. Mondays and Fridays are remote-friendly.",
        "Core collaboration hours are 10:00 to 16:00 in your local time zone. Meetings should be scheduled inside this window.",
        "New remote workers receive a one-time home office stipend of 500 dollars. Working from another country "
        "is allowed for up to 20 days per year with written approval from your manager and HR.",
    ]),
    ("Expenses and Travel", [
        "Meals are reimbursed up to 60 dollars per day while travelling for work. Alcohol is not reimbursable.",
        "Expense reports must be submitted within 30 days of the purchase. Any single expense above 1,000 dollars "
        "needs prior approval from a director.",
        "Book economy class for flights shorter than 6 hours; premium economy is permitted for flights of 6 hours or longer. "
        "Mileage for personal vehicles is reimbursed at 0.62 dollars per mile.",
    ]),
    ("Information Security", [
        "Passwords must be at least 14 characters long, and multi-factor authentication is mandatory for all company systems.",
        "All laptops use full-disk encryption. Personal USB storage devices are prohibited on company machines.",
        "Report any suspected security incident within 24 hours to security@northwind.example. "
        "Never share customer data over personal email or messaging apps.",
    ]),
    ("Benefits and Learning", [
        "The company pays 90 percent of the employee health insurance premium. Dependants can be added at the employee's cost.",
        "Each employee has a learning budget of 1,500 dollars per year for courses, books and conferences. "
        "A wellness stipend of 40 dollars per month is paid with the salary.",
        "In the United States the company matches 401(k) contributions up to 4 percent of salary.",
    ]),
]

FAQ_TABLE = [
    ["Plan", "Price per month", "Users", "Storage", "API rate limit"],
    ["Starter", "$29", "3", "10 GB", "60 requests per minute"],
    ["Team", "$99", "15", "100 GB", "600 requests per minute"],
    ["Enterprise", "Custom", "Unlimited", "1 TB", "6,000 requests per minute"],
]

SALES_ROWS = [  # region, quarter, product, units, revenue_usd
    ("North America", "Q1", "Atlas Team", 210, 249900), ("North America", "Q1", "Atlas Enterprise", 34, 408000),
    ("North America", "Q2", "Atlas Team", 245, 291550), ("North America", "Q2", "Atlas Enterprise", 41, 492000),
    ("North America", "Q3", "Atlas Team", 260, 309400), ("North America", "Q3", "Atlas Enterprise", 45, 540000),
    ("North America", "Q4", "Atlas Team", 301, 358190), ("North America", "Q4", "Atlas Enterprise", 52, 624000),
    ("EMEA", "Q1", "Atlas Team", 120, 142800), ("EMEA", "Q1", "Atlas Enterprise", 18, 216000),
    ("EMEA", "Q2", "Atlas Team", 134, 159460), ("EMEA", "Q2", "Atlas Enterprise", 22, 264000),
    ("EMEA", "Q3", "Atlas Team", 151, 179690), ("EMEA", "Q3", "Atlas Enterprise", 25, 300000),
    ("EMEA", "Q4", "Atlas Team", 170, 202300), ("EMEA", "Q4", "Atlas Enterprise", 29, 348000),
    ("APAC", "Q1", "Atlas Team", 85, 101150), ("APAC", "Q1", "Atlas Enterprise", 11, 132000),
    ("APAC", "Q2", "Atlas Team", 99, 117810), ("APAC", "Q2", "Atlas Enterprise", 14, 168000),
    ("APAC", "Q3", "Atlas Team", 118, 140420), ("APAC", "Q3", "Atlas Enterprise", 19, 228000),
    ("APAC", "Q4", "Atlas Team", 140, 166600), ("APAC", "Q4", "Atlas Enterprise", 23, 276000),
]

RELEASE_NOTES = """# Atlas Analytics Release Notes

## v2.3.0 (2026-09-15)
- Added dark mode for all dashboards.
- Added scheduled reports that can be emailed every day, week or month.
- Added Parquet export alongside CSV and JSON.

## v2.2.1 (2026-07-02)
- Fixed a bug where CSV exports used the wrong character encoding for non-English text.
- Dashboards now load 30 percent faster thanks to query caching.

## Deprecations
- API v1 will be removed on 2027-03-31. Customers must migrate to API v2 before that date.
- The legacy PDF report builder will be retired in v3.0.
"""


def make_handbook() -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = []
    for i, (title, paragraphs) in enumerate(HANDBOOK):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Title"] if i == 0 else styles["Heading1"]))
        story.append(Spacer(1, 12))
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(OUT / "Northwind_Employee_Handbook.pdf"), pagesize=A4,
                      title="Northwind Labs Employee Handbook", author="Sample data").build(story)


def make_faq() -> None:
    import docx

    d = docx.Document()
    d.add_heading("Atlas Analytics Product FAQ", level=1)
    d.add_paragraph("Atlas Analytics is a dashboard and reporting product for retail teams.")
    d.add_heading("Pricing and Plans", level=1)
    d.add_paragraph("Atlas Analytics is available in three plans. All prices are billed monthly.")
    table = d.add_table(rows=len(FAQ_TABLE), cols=len(FAQ_TABLE[0]))
    for r, row in enumerate(FAQ_TABLE):
        for c, cell in enumerate(row):
            table.cell(r, c).text = cell
    d.add_heading("Refunds and Cancellation", level=1)
    d.add_paragraph("New customers can request a full refund within 14 days of their first payment. "
                    "You can cancel at any time and keep access until the end of the current billing period.")
    d.add_heading("Reliability and Support", level=1)
    d.add_paragraph("We guarantee 99.9 percent uptime under our service level agreement. "
                    "Standard support is available Monday to Friday, 9:00 to 18:00 UTC. "
                    "Enterprise customers receive 24/7 support.")
    d.add_heading("Data and Export", level=1)
    d.add_paragraph("You can export data as CSV, JSON or Parquet. After cancellation your data is retained "
                    "for 90 days and then permanently deleted. Data is hosted in the US and EU regions.")
    d.save(OUT / "Atlas_Analytics_FAQ.docx")


def make_csv_and_md() -> None:
    lines = ["region,quarter,product,units_sold,revenue_usd"]
    lines += [",".join(map(str, row)) for row in SALES_ROWS]
    (OUT / "regional_sales_2026.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "release_notes.md").write_text(RELEASE_NOTES, encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_handbook()
    make_faq()
    make_csv_and_md()
    print("Wrote:", ", ".join(sorted(p.name for p in OUT.iterdir())))
