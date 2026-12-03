# SOURCE MAPPING: Adapted from the uploaded prototype's tendergyan_prompt.py.
# The prototype README maps FIELD_KEYWORDS, extract_prioritized_sections(),
# prepare_tender_content(), the Tender Overview field set and prompt to
# TenderGyan's upload_services.py. The original TG application files are untouched.
"""
TenderGyan Tender Overview prompt and section-prioritisation logic.

Adapted from upload_services.py in the supplied TenderGyan source ZIP.
The extraction fields, wording, keyword groups, and 12-section prioritisation
approach are retained. One malformed quotation in the source prompt's
quantity description was repaired so this standalone Python file is valid.
"""

FIELD_KEYWORDS = {
    "tender_number": [
        "tender no", "tender number", "rfp no", "rfq no", "notice no", "gem/",
        "tender id", "reference no", "procurement no", "bid no", "invitation no", "nit no"
    ],
    "organization_details": [
        "issued by", "tender issuing authority", "procuring entity", "buyer", "purchaser",
        "organization", "department", "ministry", "authority", "issued on behalf"
    ],
    "due_date": [
        "due date", "submission date", "closing date", "last date", "deadline",
        "submit by", "closing time", "tender closing", "bid submission",
        "final submission", "tender due", "closing on"
    ],
    "bid_opening_date": [
        "bid opening", "opening of bids", "technical bid opening",
        "financial bid opening", "price bid opening", "opening date"
    ],
    "bid_offer_validity": [
        "bid validity", "offer validity", "tender validity", "valid for",
        "validity period", "validity of bid", "offer to remain valid", "validity days"
    ],
    "emd_amount": [
        "emd", "earnest money", "bid security", "tender security", "security deposit",
        "bid deposit", "performance guarantee", "bank guarantee", "dd", "demand draft"
    ],
    "estimated_cost": [
        "estimated cost", "project cost", "approximate cost", "estimated value",
        "value of work", "tender value", "budget estimate", "approx value"
    ],
    "qualification_criteria": [
        "eligibility", "qualification", "qualified bidder", "technical qualification",
        "minimum turnover", "experience", "similar work", "past performance",
        "financial capacity", "technical capacity", "prequalification", "eligibility criteria"
    ],
    "question_deadline": [
        "clarification", "query", "question", "doubt", "pre-bid meeting",
        "queries deadline", "clarification deadline", "last date for queries",
        "questions by", "clarifications by", "pre-bid conference"
    ],
    "reverse_auction": [
        "reverse auction", "e-auction", "auction", "tie", "L1", "GeM",
        "lowest bid", "bid tie", "auction process", "e-bidding", "dutch auction"
    ],
    "rejection_criteria": [
        "rejection", "disqualification", "invalid bid", "non-responsive",
        "rejected if", "disqualified", "elimination criteria", "grounds for rejection",
        "bid rejection", "non-compliance"
    ],
    "msme_preferences": [
        "msme", "micro small medium", "ssi", "small scale", "purchase preference",
        "price preference", "msme benefit", "small enterprise", "startup",
        "womens entrepreneurship", "sc/st entrepreneur"
    ],
    "border_country_clause": [
        "border", "china", "pakistan", "sharing land border", "security clearance",
        "country restriction", "banned countries", "prohibited countries",
        "prior security clearance", "competent authority approval"
    ],
    "technical_specifications": [
        "technical specification", "technical requirement", "scope of work",
        "deliverables", "product specification", "service requirement"
    ],
    "payment_terms": [
        "payment", "payment terms", "payment schedule", "payment milestone",
        "advance payment", "invoice", "billing", "payment condition"
    ],
    "performance_security": [
        "performance security", "performance guarantee", "performance bond",
        "contract security", "post award security"
    ],
    "evaluation_criteria": [
        "evaluation", "selection criteria", "technical evaluation",
        "commercial evaluation", "scoring", "weightage", "evaluation methodology"
    ],
    "scope_of_work": [
        "scope of work", "scope of supply", "work scope", "deliverables",
        "project scope", "work description", "service scope"
    ],
    "performance_standards": [
        "performance standard", "quality standard", "performance requirement",
        "service level", "quality requirement", "technical standard"
    ],
    "documentation_requirements": [
        "documents required", "documentation", "certificates required",
        "supporting documents", "annexures", "attachments", "forms to be submitted"
    ],
    "products_table": [
        "bill of quantity", "boq", "items to be supplied", "products to be supplied",
        "list of items", "schedule of requirements", "material list", "product list",
        "items required", "goods to be supplied", "deliverables", "scope of supply",
        "item description", "product description", "quantity required", "delivery schedule",
        "consignee", "delivery address", "specification", "technical specification"
    ],
}


def _calculate_section_relevance(section_text, keywords):
    text_lower = section_text.lower()
    score = 0
    for keyword in keywords:
        count = text_lower.count(keyword.lower())
        score += count * len(keyword.split())
    return score / (len(section_text) / 1000)


def extract_prioritized_sections(text_content, field_keywords=FIELD_KEYWORDS):
    """Same keyword-context extraction and scoring approach as TenderGyan."""
    text_lower = text_content.lower()
    prioritized_sections = []
    found_positions = set()

    for field, keywords in field_keywords.items():
        field_sections = []
        for keyword in keywords:
            start_pos = 0
            while True:
                pos = text_lower.find(keyword.lower(), start_pos)
                if pos == -1:
                    break
                if not any(abs(pos - found_pos) < 300 for found_pos in found_positions):
                    context_start = max(0, pos - 800)
                    context_end = min(len(text_content), pos + 800)
                    context = text_content[context_start:context_end]
                    relevance = _calculate_section_relevance(context, keywords)
                    field_sections.append({
                        "text": (
                            f"\n--- SECTION: {field.upper().replace('_', ' ')} "
                            f"(keyword: '{keyword}', score: {relevance:.2f}) ---\n"
                            f"{context}\n"
                        ),
                        "score": relevance,
                    })
                    found_positions.add(pos)
                start_pos = pos + 1
        field_sections.sort(key=lambda item: item["score"], reverse=True)
        prioritized_sections.extend(field_sections[:3])

    prioritized_sections.sort(key=lambda item: item["score"], reverse=True)
    return [section["text"] for section in prioritized_sections]


def prepare_tender_content(text_content, max_content_length=120000):
    """Mirrors TenderGyan's top-12 prioritised sections + document content."""
    prioritized = extract_prioritized_sections(text_content)
    if prioritized:
        priority_content = "\n".join(prioritized[:12])
        remaining_length = max_content_length - len(priority_content)
        main_content = text_content[:remaining_length] if remaining_length > 0 else ""
        return priority_content + "\n\n--- FULL DOCUMENT CONTENT ---\n" + main_content
    return text_content[:max_content_length]


def build_tender_overview_instructions(hyperlinks=None):
    links = ", ".join(hyperlinks or []) if hyperlinks else "No hyperlinks found in document"
    # This is the TenderGyan production prompt's requested field set and
    # instructions, adapted only to make it a valid standalone Python string.
    return f"""You are an expert tender document analyzer. Extract information from the document and return ONLY a valid JSON object.

CRITICAL JSON REQUIREMENTS:
- Return ONLY the JSON object, no other text before or after
- Use proper JSON escaping (\\n for newlines, \\" for quotes)
- Do not include trailing commas
- Ensure all field values are strings
- Do not use markdown code blocks

Extract these fields from the tender document:

{{
    "tender_number": "Complete tender reference number",
    "organization_details": "Full issuing authority name and details",
    "due_date": "Submission deadline with date and time",
    "bid_opening_date": "Bid opening date and time",
    "bid_offer_validity": "Get the bid offer validity in days and also calculate the exact validity end date by adding those days to the tender end date. Format: '120 Days (Valid Until: DD-MM-YYYY)'.",
    "emd_amount": "EMD/security deposit amount and details. The currency in Indian format — use the 'Rs.' prefix and Indian-style comma placement (e.g., 'Rs. 2,30,234.00' or 'Rs. 1,05,00,000.00').",
    "estimated_cost": "Estimated cost if available and the currency in Indian format — use the 'Rs.' prefix and Indian-style comma placement (e.g., 'Rs. 2,30,234.00' or 'Rs. 1,05,00,000.00').",
    "question_deadline": "Last date and time for submitting queries or clarifications. Also get Email address(es) for submitting pre-bid queries and clarifications",
    "performance_security": "Performance guarantee requirements",
    "payment_terms": "Payment schedule and conditions",
    "qualification_criteria": "Bidder qualification requirements",
    "evaluation_criteria": "Bid evaluation methodology",
    "technical_specifications": "Technical requirements and standards",
    "scope_of_work": "Work scope and deliverables",
    "performance_standards": "Quality and performance requirements",
    "reverse_auction": "Auction process details if applicable",
    "msme_preferences": "MSME benefits and preferences",
    "border_country_clause": "Restrictions for border countries",
    "rejection_criteria": "Bid rejection conditions",
    "documentation_requirements": "Required documents for submission",
    "products_table": [
        {{
            "product_name": "List names of all products/product numbers, materials, or equipment the supplier must provide, from sections like BOQ, Scope of Work, or Technical Specs. For EACH item, embed its full technical specifications directly into the name — include sizes, models, capacity/ratings, material grade, make/standard and any other distinguishing specs found anywhere in the document text. Only include specifications that actually appear in the document text. Do NOT append notes, placeholders or boilerplate. If no specifications are found for an item, return only the plain product name with nothing appended.",
            "quantity": "Extract the exact quantity mentioned for this item/product/service.",
            "delivery_days": "Extract delivery timeline, completion period, or project duration mentioned for this item/product/service (e.g., '30 Days', '3 Months').",
            "consignee_name": "Extract the recipient name, consignee, end user, or department mentioned for delivery. If multiple, list them separated by commas.",
            "delivery_address": "Extract the complete delivery address, location, or site mentioned for this item/product/service. Include city, state, and specific location details.",
            "specification_link": "Review the document hyperlinks below. Include only links specifically related to this product's specifications, BOQ, or technical details. If links exist, return comma-separated URLs; if no links exist, return 'Documents not available'. Hyperlinks: " + links
        }}
    ],
    "additional_details": "Extract remaining important details, conditions, clauses, or notes not covered above. Include mandatory, compliance-related, or bidder-critical information. Review all hyperlinks and exclude those already used in products_table specification_link. Include remaining links with short meaningful labels. Header for links section must be 'Documents'. Don't use bold letters. Hyperlinks: " + links
}}

For each field:
- If information is found, extract it clearly
- If not found, use "Not specified in document"
- For complex information, use \\n to separate points
- Keep field values concise but complete
- Use ** for emphasis within strings when needed
- If multiple items/products/services exist, include all of them in the "products_table" array"""


def build_tender_overview_prompt(enhanced_content, hyperlinks=None):
    return f"""{build_tender_overview_instructions(hyperlinks)}

Document content:
{enhanced_content}

Return only the JSON object:"""
