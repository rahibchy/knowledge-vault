"""Build the binary sample documents (PDF, DOCX, PPTX) in samples/work/ (the "Lumen Desk" sample project).

The generated files are committed, so users never need to run this. It exists so the
samples are reproducible. Needs the dev requirements: pip install -r requirements-dev.txt
"""

from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "work"
NOTICE = "Sample document. Lumen Desk is a fictional company created for this demo."

# --- Service Level Agreement (PDF, one topic per page so citations show page numbers) -----------

SLA_PAGES = [
    ("Lumen Desk Service Level Agreement", [
        NOTICE,
        "Version 4.1, effective 1 January 2026.",
        "1. Scope. This Service Level Agreement (SLA) applies to customers on the Growth and Enterprise plans. "
        "The Starter plan has no uptime commitment.",
        "2. Uptime commitment. Lumen Desk will be available at least 99.9% of each calendar month for Growth "
        "customers and at least 99.95% for Enterprise customers. Uptime is measured by our external monitoring "
        "from three regions, and published on status.lumendesk.example.",
        "3. Exclusions. Downtime does not count against the commitment when it is caused by scheduled "
        "maintenance announced at least 72 hours in advance, by the customer's own systems or integrations, "
        "or by events outside our reasonable control.",
        "4. Scheduled maintenance. Maintenance windows are on Sundays between 02:00 and 04:00 UTC. We aim "
        "for zero-downtime deployments; planned downtime is limited to 4 hours per quarter.",
    ]),
    ("Service credits", [
        "5. Service credits. If monthly uptime falls below the commitment, the customer receives a credit "
        "on the monthly fee for the affected workspace:",
        "- Uptime below the commitment but at least 99.0%: 10% credit.",
        "- Uptime below 99.0% but at least 95.0%: 25% credit.",
        "- Uptime below 95.0%: 50% credit.",
        "6. How to claim. Credits must be requested by email to support within 30 days after the end of the "
        "month in which the downtime happened. Credits are applied to the next invoice. They are not paid "
        "out in cash and do not exceed 50% of the monthly fee.",
        "7. Sole remedy. Service credits are the customer's only remedy for missing the uptime commitment, "
        "except that Enterprise customers may terminate the contract if uptime is below 99.0% in three "
        "consecutive months.",
    ]),
    ("Support response times", [
        "8. Priority levels.",
        "- Priority 1 (P1): the service is down or unusable for all agents.",
        "- Priority 2 (P2): a major feature is broken and there is no workaround.",
        "- Priority 3 (P3): a minor issue, a question, or a feature request.",
        "9. First response targets. Growth: P1 within 1 hour, 24/7; P2 within 4 business hours; P3 within "
        "1 business day. Enterprise: P1 within 15 minutes, 24/7; P2 within 2 hours; P3 within 8 business hours.",
        "10. Business hours are 08:00 to 20:00 in the customer's chosen region (US Eastern or Central European "
        "Time), Monday to Friday, excluding public holidays.",
        "11. Escalation. Enterprise customers can escalate any P1 or P2 ticket to the on-call engineering "
        "manager by phone. Growth customers escalate through their account manager.",
    ]),
]

# --- Sales playbook (DOCX, headings plus a discount approval table) ------------------------------

PLAYBOOK = [
    ("title", "Lumen Desk Sales Playbook 2026"),
    ("p", NOTICE),
    ("h1", "Ideal customer profile"),
    ("p", "Our best customers are B2B software and e-commerce companies with 10 to 200 support agents, "
          "currently using a shared email inbox or an older helpdesk they have outgrown. The economic buyer "
          "is usually the Head of Support or VP of Customer Experience; IT and security join for Enterprise deals."),
    ("p", "Poor fit: teams under 5 agents (send them to self-serve Starter), call-centre teams that are mainly "
          "voice, and healthcare companies that need HIPAA (we do not sign BAAs)."),
    ("h1", "Discovery questions"),
    ("p", "How many tickets does the team handle per month, and in which channels?"),
    ("p", "What are your current first response time and CSAT, and what targets has leadership set?"),
    ("p", "Which CRM and e-commerce tools must the helpdesk connect to?"),
    ("p", "Who signs off on new software, and is there a security review?"),
    ("h1", "Demo flow"),
    ("p", "Keep demos to 30 minutes. Show the shared inbox with the prospect's own channel mix, then one "
          "automation rule that solves a pain they mentioned in discovery, then reporting. Save AI Reply Assist "
          "for the end and only if they have a help center with at least 50 articles."),
    ("h1", "Discount approval"),
    ("p", "List price is the default. Discounts need approval at the levels below and must be recorded in "
          "the CRM before the quote is sent."),
    ("table", [
        ["Discount off list price", "Who can approve", "Conditions"],
        ["Up to 10%", "Account executive", "Annual prepaid contract"],
        ["10% to 20%", "Sales manager", "At least 20 agents or a 2-year term"],
        ["20% to 30%", "VP of Sales", "At least 50 agents; written business case"],
        ["Above 30%", "CEO and CFO together", "Strategic logos only"],
    ]),
    ("p", "A 2-year prepaid contract earns an extra 5% on top of the approved discount. Nonprofit pricing "
          "(30% off) is a standard program and does not need approval."),
    ("h1", "Handling common objections"),
    ("p", "\"Your price is higher than our current tool.\" Compare total cost: light users are free in Lumen "
          "Desk, and automation usually saves 15 to 25% of agent time within the first quarter."),
    ("p", "\"Migration sounds risky.\" Offer a test migration in week 2 of onboarding and point to the 4-week "
          "onboarding plan. Growth customers with 25+ agents get a named CSM."),
    ("p", "\"We need single sign-on.\" SAML SSO is Enterprise only. Do not promise it on Growth."),
    ("h1", "Targets and handover"),
    ("p", "Trial-to-paid conversion target is 25%. Every closed deal is handed to onboarding within 1 "
          "business day using the handover form, including the success metrics agreed in discovery."),
]

# --- Quarterly business review (PPTX) ------------------------------------------------------------

DECK = [
    ("Q3 2026 Business Review", [NOTICE, "Prepared for the board, October 2026"]),
    ("Headline numbers", [
        "Annual recurring revenue (ARR): $4.2M at the end of Q3, up 38% year on year",
        "Paying customers: 610, up from 520 at the end of Q2",
        "Net revenue retention (NRR): 112%",
        "Gross revenue churn: 1.4% per month",
    ]),
    ("Growth drivers", [
        "Growth plan is 64% of new ARR",
        "AI Reply Assist attached to 22% of new Growth deals in its first full quarter",
        "EU data residency helped close 14 European deals",
    ]),
    ("Efficiency", [
        "CAC payback period: 14 months (target: 12 months)",
        "Trial-to-paid conversion: 21% (target: 25%)",
        "Gross margin: 79%",
    ]),
    ("Top churn reasons in Q3", [
        "1. Company shut down or was acquired (31% of churned ARR)",
        "2. Moved to a cheaper tool after downsizing (24%)",
        "3. Missing voice / call-centre features (18%)",
    ]),
    ("Q4 priorities", [
        "Launch the Salesforce integration on the Growth plan as a paid add-on",
        "Raise trial conversion to 25% with guided onboarding in the trial",
        "Hire two account executives for the EU",
    ]),
]


def build_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_margins(20, 20, 20)
    for heading, paragraphs in SLA_PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 9, heading)
        pdf.ln(3)
        pdf.set_font("Helvetica", size=11)
        for text in paragraphs:
            pdf.multi_cell(0, 6, text)
            pdf.ln(2)
    pdf.output(str(SAMPLES / "service-level-agreement.pdf"))


def build_docx() -> None:
    from docx import Document

    document = Document()
    for kind, content in PLAYBOOK:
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
    document.core_properties.title = "Lumen Desk Sales Playbook 2026"
    document.save(SAMPLES / "sales-playbook.docx")


def build_pptx() -> None:
    from pptx import Presentation

    deck = Presentation()
    for index, (title, bullets) in enumerate(DECK):
        slide = deck.slides.add_slide(deck.slide_layouts[0 if index == 0 else 1])
        slide.shapes.title.text = title
        body = slide.placeholders[1].text_frame
        body.text = bullets[0]
        for bullet in bullets[1:]:
            body.add_paragraph().text = bullet
    deck.save(SAMPLES / "q3-business-review.pptx")


if __name__ == "__main__":
    build_pdf()
    build_docx()
    build_pptx()
    print("Built:", ", ".join(p.name for p in sorted(SAMPLES.iterdir())))
