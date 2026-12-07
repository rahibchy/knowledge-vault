"""Build the PDF and DOCX documents of the "Home" sample project in samples/home/.

The Markdown, text, HTML and CSV files in that folder are written by hand. The generated files are
committed, so users never need to run this. Needs the dev requirements: pip install -r requirements-dev.txt
"""

from pathlib import Path

HOME = Path(__file__).resolve().parent.parent / "samples" / "home"
NOTICE = "Sample document about a fictional person (Alex Morgan, Riverton), created for the KnowledgeVault demo."

# --- Apartment lease (PDF, one topic per page; a list item is a table) -------------------------------

LEASE_PAGES = [
    ("Residential Lease Agreement", [
        NOTICE,
        "Parties. Landlord: Marlow Property Ltd (contact: Sam Okafor, sam.okafor@example.com, 555-0123). "
        "Tenant: Alex Morgan. Property: 14 Alder Court, Flat 3, Riverton.",
        "1. Term. The lease starts on 1 September 2026 and runs for 12 months, ending on 31 August 2027.",
        "2. Rent. Monthly rent is $1,150.00, due on the 1st day of each month by bank transfer. The rent is fixed "
        "for the whole term.",
        "3. Security deposit. The tenant pays a deposit of $1,725.00 (1.5 months' rent) before moving in. The "
        "landlord holds it in a protected account and returns it within 21 days after the tenant leaves, minus "
        "any documented damage beyond normal wear.",
        "4. Late payment. If rent is paid after the due date, the following late fees apply:",
        [
            ["Days late", "Late fee"],
            ["1 to 5 days", "No fee"],
            ["6 to 15 days", "5% of monthly rent ($57.50)"],
            ["16 to 30 days", "10% of monthly rent ($115.00)"],
            ["More than 30 days", "Notice of default"],
        ],
    ]),
    ("Notice, pets and repairs", [
        "5. Ending or not renewing the lease. Either party must give at least 60 days' written notice to end the "
        "lease at the end of the term or not to renew it. If neither party gives notice, the lease continues "
        "month to month at the same rent, and then either party can end it with 30 days' notice.",
        "6. Pets. One cat or one small dog weighing under 10 kg is allowed with the landlord's written consent "
        "and a refundable pet deposit of $300.00. No other pets are allowed.",
        "7. Repairs by the landlord. The landlord is responsible for the structure, roof, heating and the boiler, "
        "plumbing, electrical wiring and appliances supplied with the flat. Report problems by email; urgent "
        "repairs (no heating, flooding, no power) go to 555-0199 and are attended within 24 hours.",
        "8. Repairs by the tenant. The tenant handles light bulbs, smoke alarm batteries, keeping drains clear, "
        "and any damage the tenant or guests cause. The tenant pays for blockages and small fixes costing under "
        "$75.00.",
        "9. Other terms. No smoking inside the flat. Guests may stay up to 14 nights in a row without notice.",
        "Signed: Alex Morgan (tenant) and Sam Okafor for Marlow Property Ltd (landlord), 20 August 2026.",
    ]),
]

# --- Car insurance policy schedule (PDF) ------------------------------------------------------------

INSURANCE_PAGES = [
    ("Car Insurance Policy Schedule", [
        NOTICE + " Brightwater Motor Insurance is a fictional company.",
        "Policy number: BMI-4471-2026. Policyholder: Alex Morgan, 14 Alder Court, Flat 3, Riverton.",
        "Vehicle: 2019 Kestrel Hatch 1.4, registration RV19 KST. Use: social, domestic and commuting.",
        "Policy period: 15 January 2026 to 14 January 2027. The policy renews on 15 January 2027 unless "
        "cancelled; a renewal quote is sent about 21 days before the end date.",
        "Annual premium: $842.00, paid in full. Cancelling in the middle of the period costs a $40.00 admin fee.",
        "Named drivers: Alex Morgan (policyholder) and Jamie Morgan (sibling, added 1 June 2026). "
        "No other drivers are covered.",
        "Breakdown cover: Yes. Roadside assistance and recovery to a garage within the country are included "
        "(call 555-0150). European breakdown cover is not included.",
        "No-claims bonus: 5 years.",
    ]),
    ("Excess amounts and cover limits", [
        "Excess is the amount you pay towards each claim. Amounts depend on the type of claim:",
        [
            ["Claim type", "Excess"],
            ["Accident (at fault or not)", "$400"],
            ["Windscreen repair", "$75"],
            ["Windscreen replacement", "$150"],
            ["Theft or fire", "$500"],
            ["Driver under 25 (added to the above)", "$250"],
        ],
        "Windscreen claims are limited to 2 per policy period and do not affect the no-claims bonus.",
        "Cover limits:",
        [
            ["Cover", "Limit"],
            ["Third-party property damage", "$1,000,000"],
            ["Own car (accident, theft, fire)", "Market value, up to $18,000"],
            ["Personal belongings in the car", "$500"],
            ["Courtesy car", "Up to 14 days while repairs are carried out"],
            ["Legal expenses", "$50,000"],
        ],
    ]),
]

# --- Mobile phone contract (DOCX) -------------------------------------------------------------------

CONTRACT = [
    ("title", "Tidewave Mobile - Plan 40 Contract Summary"),
    ("p", NOTICE + " Tidewave Mobile is a fictional company."),
    ("h1", "Your plan"),
    ("p", "Customer: Alex Morgan. Number: 555-0134. Plan: Plan 40, 24-month contract."),
    ("p", "Monthly price: $32.00, billed on the 20th of each month. The contract started on 20 June 2025 and "
          "ends on 19 June 2027."),
    ("p", "Data allowance: 40 GB per month in the home country. After 40 GB, speeds are reduced to 1 Mbps until "
          "the next billing date. Calls and texts are unlimited."),
    ("h1", "Ending the contract early"),
    ("p", "If you cancel before the end date, you pay an early termination fee equal to a percentage of the "
          "monthly charges remaining, depending on which month of the contract you cancel in:"),
    ("table", [
        ["Contract month", "Early termination fee"],
        ["Months 1 to 12", "80% of remaining monthly charges"],
        ["Months 13 to 18", "50% of remaining monthly charges"],
        ["Months 19 to 24", "25% of remaining monthly charges"],
    ]),
    ("p", "You can leave without a fee in the last 30 days of the contract. Give 30 days' notice. Tidewave "
          "raises prices only once a year, by no more than 4%; if the price rises, you may cancel without a fee "
          "within 30 days."),
    ("h1", "Roaming"),
    ("table", [
        ["Zone", "Countries", "Terms"],
        ["Zone 1", "Neighbouring countries", "Included, up to 12 GB per month"],
        ["Zone 2", "Rest of Europe and North America", "$8.00 day pass, 5 GB per day"],
        ["Zone 3", "Everywhere else", "Not included; roaming is blocked unless you buy a pass"],
    ]),
    ("p", "Roaming is switched off if you use more than 12 GB in Zone 1 in a month, until the next billing date."),
    ("h1", "Contact"),
    ("p", "Customer care: 555-0134 or care@tidewave.example.com."),
]


def build_pdf(filename: str, pages: list) -> None:
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_margins(20, 20, 20)
    for heading, items in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 9, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", size=11)
        for item in items:
            if isinstance(item, list):
                with pdf.table(text_align="LEFT") as table:
                    for row_values in item:
                        row = table.row()
                        for value in row_values:
                            row.cell(value)
                pdf.ln(4)
            else:
                pdf.multi_cell(0, 6, item, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2)
    pdf.output(str(HOME / filename))


def build_docx() -> None:
    from docx import Document

    document = Document()
    for kind, content in CONTRACT:
        if kind == "title":
            document.add_heading(content, level=0)
        elif kind == "h1":
            document.add_heading(content, level=1)
        elif kind == "p":
            document.add_paragraph(content)
        elif kind == "table":
            table = document.add_table(rows=len(content), cols=len(content[0]))
            table.style = "Light Grid Accent 1"
            for r, row in enumerate(content):
                for c, value in enumerate(row):
                    table.cell(r, c).text = value
    document.core_properties.title = "Tidewave Mobile Plan 40 Contract Summary"
    document.save(HOME / "mobile-phone-contract.docx")


if __name__ == "__main__":
    HOME.mkdir(parents=True, exist_ok=True)
    build_pdf("apartment-lease.pdf", LEASE_PAGES)
    build_pdf("car-insurance-schedule.pdf", INSURANCE_PAGES)
    build_docx()
    print("Built:", ", ".join(p.name for p in sorted(HOME.iterdir())))
