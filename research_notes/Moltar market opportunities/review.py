"""Publication overlay for the supplied PSV rows. See Challenges.md §§2–5.

Never write back to the sector files. Direct/Adjacent grades describe workflow
documentation only. All decisions, controls and gates are proposals.
"""

REVIEW = {
    1: ("Experiment",
        "First check what a technician can open after sync with the radio off. A complaint can describe the same repair in different words.",
        "Find a rental machine’s earlier order and mechanic’s note from a reworded complaint",
        "Texada Mobile asset history; cached asset-filtered orders with shop aliases and full-text search; MaintainX Assist where deployed",
        "Cleared, redacted closed orders and comments for a confirmed serial and asset ID, with last sync and order status",
        "Search by symptom without an order number or connection. Open the original note for verification.",
        "Mean seconds through the correct order and note citation per complaint, including verification and fallback",
        "Cached search ties, comment export is barred, a wrong asset is cited or a mandatory online step still blocks completion.",
        "Log time to first correct opening, actual idle time and wrong-asset matches. Include routine IDs, identical machines, reopened orders and absent notes. No repair advice.",
        "Y18,Y19,V09,D21"),
    90: ("Experiment",
        "An invoice line and a signed schedule can name the same service differently. A page, line and period give independent reviewers a precise test.",
        "Locate a contract page for a separately billed E-Rate fee or refer conflicting or missing support",
        "Provider contract search and USAC Form 471 lookup; table linking fee aliases to contract pages",
        "One cleared, redacted funding request number, approved line, service period, bill, signed schedules and applicable amendments with original page numbers",
        "Rank fee descriptions across the signed documents so the reviewer can inspect a differently named charge and any exceptions.",
        "Median seconds per fee through acceptance of the correct page, line and period or a justified referral",
        "Aliases tie, page provenance fails, or a fee is attributed to another customer, period or service.",
        "Count unsupported matches and missed support. Include expired terms, missing amendments and equal totals for different services. Preserve official retention, filing and USAC eligibility review.",
        "Z01,Z02,Z05"),
    175: ("Experiment",
        "USGS documents report requirements and errors. Mapping a reviewer’s wording to a clause is inferred and can be tested with constructed comments.",
        "Suggest a lidar report requirement for a reviewer’s comment and check the order and report",
        "Edition-specific template linked to report requirements, USGS error dictionary and exact text search",
        "Credited USGS text and labeled comments; separately cleared task order, report versions, third-party standards and real comments for later testing",
        "Find the wording behind a missing or inaccurate report item within the externally confirmed contract edition.",
        "Median seconds per comment to verify edition, clause, report passage and error type or justify referral",
        "The template ties, the wrong edition is cited, or graphics or point clouds are required to resolve the question.",
        "Hold out projects. Test overrides and the version-reporting rule before and after 2025 rev. A. An analyst checks missing versus inaccurate text. No survey acceptance.",
        "Z17"),
    57: ("Partner",
        "A plant must show recurrence that tags or its quality system miss. The proposed match across descriptions needs expert labels.",
        "Find a similar prior quality alert and its proposed preventive action",
        "Odoo tags, saved filters and synonym search; installed recurrence checker such as Veeva QMS",
        "Supplier-cleared alerts by site, vendor, part revision and cutoff, with separate corrective and proposed preventive fields",
        "Match a differently described defect to an older alert and open the proposed prevention field separately from the immediate fix.",
        "Median seconds per expert-confirmed recurrence pair with the correct proposed action field",
        "Existing filters or recurrence checks tie, or a proposal is mistaken for completed or effective action.",
        "Count false matches and missed recurrences, including similar symptoms on other parts. The quality owner decides applicability.",
        "Z03,Z04"),
    75: ("Partner",
        "Procurement and counsel must establish complete amendment coverage and a reason to work outside the contract system.",
        "Locate renewable certificate exclusivity, duration, reservation and regulatory-use clauses for review",
        "Linked contracts and amendments, clause tags, proximity search and counsel’s checklist; enabled contract assistant",
        "One authorized redacted deal, all controlling schedules and amendments as of claim date, EPA criteria and separate retirement evidence",
        "Search alternative wording for retained environmental attributes across the approved deal while limiting exposure of terms.",
        "Median seconds per deal to verify all applicable clauses and carve-outs or document a gap",
        "Contract tools tie, amendments are incomplete, or a clause is treated as proof of ownership or retirement.",
        "Check each controlling document and missed exclusions. Counsel verifies rights and regulatory use; verify certificate retirement separately before any claim.",
        "Z01,Z02,Z21"),
    98: ("Partner",
        "Document control must show a gap after enabling existing cross-document search and agent features.",
        "Suggest issued text references for a human-prepared construction request for information",
        "AIA G716 review with enabled Procore agents, offline Fieldwire downloaded text and linked files",
        "Project-, subcontractor- and form-cleared sheet notes, specification issue and reviewed submittal text with status and cutoff",
        "Find references for a field term that differs across issued sheets, specifications and submittals.",
        "Median elapsed seconds per reviewer-accepted RFI reference list, including visual checks",
        "Installed tools tie, drawings or markups carry the answer, or a controlling revision is omitted.",
        "Verify issue and submittal status against originals and count wrong status. Staff prepare the RFI. No authorization of changes, time or cost.",
        "Z06,Z07"),
    127: ("Partner",
        "The dispute desk needs original evidence and terminal records. The value of a search depends on exceptions a dated checklist misses.",
        "Retrieve the US equipment-return evidence checklist for manual inspection of originals",
        "Maersk US export rules, terminal/date checklist, mailbox search and BlueCargo where available",
        "Carrier rule, location, shift, waiver date and terminal time zone, authorized terminal records, original captures and alternate-return email",
        "Find the capture windows and regional routing from a description of unavailable return slots, keeping rail reservations separate.",
        "Staff minutes per assigned waiver file through inspection, at equal gap detection and false-alarm rates",
        "Originals are unavailable or the simpler control matches accepted outcomes within the predeclared margin at lower total burden.",
        "Check all locations/shifts, 06:00–noon the day before and 06:00–09:00 on the date, terminal time. Check email before the first waiver day, LA/Long Beach routing and pre/post-return route. Terminal data prevails. No authentication or waiver prediction.",
        "Z09"),
    158: ("Partner",
        "An English land agent must supply private parcel records and demonstrate exceptions beyond a scheme-year index.",
        "Cite the original Countryside Stewardship option and the applicable party’s notice rule for one parcel",
        "RPA transfer-in and transfer-out forms, scheme-year index and parcel/party checklist",
        "Attributed guidance, original agreement-year manual, authorized private schedules, party mapping, effective land transfer date and amendments",
        "Find the retained option and the party-specific notice trigger across older agreement language and current guidance.",
        "Median seconds per parcel with correct scope, retained options, party, notice trigger and citations",
        "Checklist rules tie, dates are unverified, or the historical manual is missing.",
        "Exclude capital-only grants. Check written notice to RPA by the incoming party taking options and by the outgoing party if any stay behind. Count applicable 90-calendar-day windows from the day after land transfer; acceptance establishes agreement transfer. Refer uncertainty to RPA.",
        "Z16"),
    218: ("Partner",
        "Archives need indexing and listening rights plus stable media versions. Existing systems already link words and clips.",
        "Suggest a timestamp for an oral-history account and verify speaker and context in the recording",
        "OHMS subject and word search; TheirStory clip citations where authorized",
        "Released interview, time-coded transcript and index bound to one media cut, with restricted passages excluded",
        "Find a described incident even when the narrator uses different words, then play the linked segment.",
        "Total elapsed seconds including playback and failed attempts per verified speaker and relevant clip",
        "Use is restricted, markers drift, the interviewer is mistaken for the narrator or the incumbent ties.",
        "Verify releases for indexing, caching and listener access. Hold out interviews; record timestamp error and contextual relevance. Establishing earliest occurrence requires checking every earlier segment.",
        "Z10,Z11,Z12"),
    282: ("Partner",
        "The import workflow is documented. A migration lead must test pre-import semantic matching against normalized names in staging.",
        "Shortlist existing corporate creators before description import for an archivist’s identity check",
        "AtoM authority search, normalized aliases, OpenRefine clustering or authorized local reconciliation",
        "Cleared authority snapshot, dated names, functions, histories, repository scope and incoming descriptions",
        "Surface a renamed body by function and history when a name differs. An archivist decides whether to link or create.",
        "Staff seconds per adjudicated identity including new bodies and post-import corrections",
        "Aliases and reconciliation tie or predecessor and successor are conflated. Never auto-merge.",
        "Rehearse exact AtoM version and mode. Description and authority imports differ; test matching history with repository mismatch. Count missed duplicates, false merges and genuinely new bodies.",
        "Z13,Z14,Z15"),
    27: ("Removed",
        "A two-route supplier checklist and existing purchase history address the stated claim.",
        "Check GPD companion-purchase evidence for one compressor return",
        "RockAuto account search by vehicle, category or part plus the dated GPD two-route checklist",
        "Dated terms and authorized same-job receipts and repair order",
        "Find alternate names for companion parts and flushing evidence split across orders.",
        "Mean seconds per return to verify required lines and flushing evidence or record gaps",
        "The checklist ties, same-job identity fails or a different brand’s terms are used.",
        "Check proof for orifice tube or expansion valve, receiver drier/accumulator and flush, or the work order recording purchases and flushing. Flag wrong-job matches. No claim approval.",
        ""),
    32: ("Removed",
        "Odoo already separates proposed changes from completed orders and offers an operation comparison.",
        "Cite the applied engineering change order and revised operation for a confirmed product",
        "Odoo Done ECO history and Operation Changes comparison for the product",
        "Authorized plant, product, bill of materials, operation text and applied release history",
        "An old shop name could lead an engineer to the introducing change when the ECO number is unknown.",
        "Median seconds per operation to cite the introducing applied revision and step",
        "The comparison view ties or a proposal is cited as released.",
        "Check for draft leakage. Leave missing effective dates unresolved; do not apply a production change.",
        ""),
    106: ("Removed",
        "Intake is documented. Dynamic prompt selection is inferred, and regular requests remain available offline.",
        "Test an approved offline observation checklist for a regular service request",
        "MaintainX regular offline intake with required fields and cached checklist; compare a branching form such as ODK Collect",
        "Site, confirmed equipment model, approved observation fields, asset aliases and form version",
        "Retrieve model-specific reporting prompts from an operator’s wording while disconnected.",
        "Median elapsed seconds per accepted request, including re-entry and sync corrections",
        "A branching form ties, sync loses observations, or a required field is omitted.",
        "Score draft completeness, re-entry and sync errors. Keep online troubleshooting separate; no diagnosis, repair advice or automatic submission.",
        "Z08,V13"),
    139: ("Removed",
        "The signed documents are available on board. Connecting an unfamiliar payroll label to a clause is an inferred task.",
        "Locate a possible shipboard pay provision for payroll review",
        "Onboard signed agreement and incorporated terms, payroll-approved code index and bookmarks",
        "One authorized person on a covered vessel, pay period, currency, effective agreement, account line and applicable schedule",
        "Search differently named allowances across the incorporated documents during an onboard review.",
        "Staff minutes per assigned query at equal clause and period accuracy, including unresolved codes",
        "Access fails or the simpler control matches accepted outcomes within the predeclared margin at lower total burden.",
        "Clear private records separately from public guidance. Preserve signed hard-copy entitlement. Count unresolved codes and disclosure. No wage calculation or compliance determination.",
        "Z16"),
    188: ("Removed",
        "One FAQ supplies the condition, menu path and phone alternative. A saved card can cover all three.",
        "Explain when Johns Hopkins paperless billing controls appear and how to opt out by phone",
        "Current provider-approved MyChart FAQ or a single saved card",
        "FAQ text on a financial transaction, Billing Summary and the customer-service option; no patient data",
        "Map a request for mailed statements to the cancellation control even when callers use informal wording.",
        "Staff seconds per correct explanation of the transaction condition, menu path and phone alternative",
        "The FAQ card ties or the explanation omits the transaction condition.",
        "Verify at least one financial transaction on the billing account as the stated condition; phone opt-out is available at any stage. Never infer account status or change billing.",
        ""),
    207: ("Removed",
        "The county overview conflicts with detailed wording. Intake staff must confirm the distinction; a maintained comparison is simpler.",
        "Distinguish Fairfax Volunteer Respite and ElderLink Respite and refer conflicting summaries to intake",
        "County-approved dated two-row comparison and current ElderLink intake contact",
        "Cleared county descriptions, service limits, periods and intake route; no client details",
        "Find the separate service descriptions behind a request for someone to sit with a relative.",
        "Staff seconds per correct program, period, care limit and conflict referral",
        "The chart ties, periods are interchanged or service hours are promised.",
        "Volunteer: up to six hours per month, companionship and supervision without personal care. ElderLink: up to six per week including personal care for eligible clients. Confirm discrepancies and availability with intake.",
        "Z20"),
    229: ("Removed",
        "The dataset metadata and field dictionary already identify the unit, establishment identifier and exceptional rows.",
        "Check why NYC restaurant inspection row counts can overstate distinct establishments",
        "NYC Open Data About page, field dictionary and exact CAMIS lookup in metadata",
        "Permitted metadata for dataset 43nn-pn8j at one release, including identifier and row caveats; omit inspection records",
        "Find the CAMIS definition and repeated-inspection caveat behind a resident’s question about counting restaurants.",
        "Total elapsed seconds per correct explanation of row unit, CAMIS and exceptional rows",
        "A dictionary filter ties, the release is wrong or rows are counted as distinct establishments.",
        "Verify CAMIS identifies establishments. Multiple violations repeat inspection details. Include no-violation inspections and establishments awaiting inspection. Check reuse terms.",
        "Z18"),
    249: ("Removed",
        "Title and platform restrictions are amenable to a compact compatibility table. Commercial reuse needs permission.",
        "Check GameShare host, receiver, mode and supported subset for an updated title",
        "Current Nintendo title and platform pages plus a compatibility table",
        "Retailer-cleared facts or links for region, console, title, software version, mode and update",
        "Bring platform direction and a title’s limited subset together when a family describes a mixed-console setup.",
        "Median seconds per correctly cited combination of host, receiver, mode, update and subset",
        "The table ties, updates cannot be maintained or the answer falsely promises compatibility.",
        "Switch 2 initiates; original Switch receives compatible games locally only. The cited collection supports up to four players for 34 games. Obtain permission before commercial packaging of Nintendo materials.",
        "Z19"),
    269: ("Removed",
        "A current venue table and the box office already cover package exceptions and live availability.",
        "Refer a potentially eligible same-day LA Phil exchange to the box office for confirmation",
        "Exchange page, package/deadline table and ticketing screen",
        "Venue-approved current-season rules, ticket class, both concert dates, exclusions and live availability check",
        "Locate the in-person emergency exception when a patron knows only the general sale rule.",
        "Median seconds per confirmed handoff with correct route and fee, counting false promises",
        "The desk chart ties or an exchange is promised before confirmation.",
        "Ordinary cutoff: 24 hours before the earlier concert. Check transferred, donated, past-dated and special-event exclusions. Recheck emergency fees ($10 subscriber; $15 Create Your Own per ticket) with the venue. Staff transact.",
        ""),
    283: ("Removed",
        "The cited checks occur at upload. An exact local comparison can eliminate the proposed pre-release error without ranking.",
        "Compare an approved audit request with a report heading before a simulated release",
        "Local exact entity and date check with aliases and required human confirmation; evaluate Suralink separately at upload",
        "Synthetic or explicitly cleared request revision, entity aliases, reporting period and internal headings; omit balances",
        "A reviewer could catch mismatches between a request and a differently worded heading despite a convincing filename.",
        "Wrong-entity or wrong-period simulated releases per identical batch at equal timely correct submissions",
        "Exact checks already prevent errors, false blocks rise or review delays correct submissions. Zero baseline errors preclude a reduction factor.",
        "Sandbox only. Never transmit a test file to an auditor. Count false blocks, accepted valid files, elapsed time and newly introduced errors. Require no added review burden. Constructed cases test detection only.",
        ""),
}

RESOLVE = {
    2: "Issued parts only, keyed by order, line and maintenance code. Exclude requested quantities.",
    28: "Use exact, range-checked integer metres for this vehicle and service event. Other representations require a schema change; never round.",
    40: "Requested shortage in pieces for this line and job card; keep full transfer demand separate.",
    45: "Use an already-approved scrap total for the exact job and shift cutoff. Never aggregate the bundle.",
    54: "Inspection sample count in whole pieces for one receipt; exclude received volume and purchase quantity.",
    87: "Use US cents for a confirmed model, customer group and revision. No determination of a personal bill.",
    112: "Use whole units for the part, room and stocktake event. Distinguish corrections from independent recounts.",
    118: "Whole spaces for a confirmed unit and revision; exclude building capacity.",
    123: "Count in whole units for the item, folder and session. A clone can reuse an ID in another folder.",
    167: "Use an already-approved permit, park, service and month total. Never sum visits or infer replacements.",
    190: "CMS uninsured/self-pay only. Confirm prebooking request (3 business days), 3–9 days ahead (1), 10+ (3), or 0–2 business-day exception. Use an approved count or add a business-day unit. Never convert to elapsed minutes or calculate a deadline.",
    238: "Run one query per revision with the same event and role scope. Compare cited counts manually; preserve conflicts in each.",
    281: "Use the already-approved standard carton total for the transfer. Keep received counts separate.",
}

EXTEND = {
    8: "Traverse explicit OEM supersession links with applicability limits. Compare the catalog tree or stock join.",
    17: "Diff the complete linked editions by model and revision. The original bulletin date alone can be identical.",
    25: "Join each estimate line to an identified supplier row; compare a keyed script and check every condition.",
    34: "Compare all designators and export exclusions for the released variant. A missing row cannot establish the reason.",
    43: "Follow explicit order-split links and statuses to every live branch. Suffix order cannot identify ancestry.",
    47: "Join project, mark, heat and report at the contracted traceability level. Preserve shared marks.",
    48: "Trace explicit split ancestry, receipt and cancellations. Compare the complete path to the existing tree.",
    50: "Join separate company traces only with documented intercompany transfers. Check all links; equal batch numbers can be unrelated.",
    60: "Compare all order results and customer exclusion rules with the issued certificate. Separate missing from authorized omission.",
    93: "Scan all extracted text for each former number. Only selectable text is enumerable; graphics require separate inspection.",
    179: "Build an audit-event viewer bound to form revision and edit session. A session reason can cover several fields; preserve field-level ambiguity.",
    231: "Implement a conditional RSVP and registration-link rule. Compare native form validation and include explicit no-reservation cases.",
}

INVENTORY = {10,12,20,27,62,77,80,84,85,100,133,135,150,227,273,278}
LIVE = {
    222: ("Find the Libby instructions for a loan that will not open offline", "loan and download state"),
    234: ("Find the KoboCollect instructions for a survey waiting to sync", "actual queue and Auto send setting"),
    239: ("Find a volunteer role description by duty and location for a live availability check", "current opening and expiry"),
    253: ("Find the instructions for changing an earbud gesture", "connected model and current settings"),
    254: ("Find the approved instructions for an unavailable offline promotion", "point-of-sale state and merchant authorization"),
    256: ("Find the applicable late-checkout guarantee and exceptions", "brand, tier and live room availability"),
    258: ("Locate the rules for connecting-room confirmations and requests", "reservation and confirmation icon"),
    270: ("Find missing-ticket instructions for an event volunteer", "authorized roster and check-in status"),
}

SPECIFIC = {
    24: "An authorized reviewer checks the added-work approval and its scope. A paid invoice alone cannot establish authorization.",
    51: "A metrologist verifies the measurement result, documented calibration chain and uncertainty contributions. Instrument identity alone is insufficient.",
    70: "Retain the discrepancy between subscriber guidance and the manual on partial-year reconciliation. Refer it to the program owner.",
    88: "Require a confirmed offer code before attributing the promotion; overlapping dates and similar maximum credits can mislead.",
    94: "Compare a revision-keyed filtered schedule and the smallest qualifying viewer download on the same device. Include required models, binaries, extracts, index, staging and rollback. If geometry is required, stop.",
    133: "The holder checks the live declaration before submission. A saved voucher can refer to changed content.",
    140: "Use only the approved statement after the event. Never choose a passenger or delay mandatory delivery.",
    143: "Require affirmative evidence to describe an offer as accepted. Preserve an unresolved response state.",
    145: "Show both the station reporting instruction and applicable claim procedure. Refer ambiguity to station staff.",
    163: "The buyer checks dated scope, claim and code against the original, then confirms current FSC validity and product category online.",
    180: "Use decoded flags only. Confirm sensor and band; do not interpret an image.",
    183: "Open the original notice in the named language with all TTY instructions intact. No generated translation or referral submission.",
    187: "Retrieve the amendment route only. Do not change or release a record.",
    191: "Use public service contacts only. Do not collect or send a complaint.",
    194: "Retrieve the original adult proxy scope. Never grant proxy rights, broaden access or disclose a record.",
    199: "Confirm applicability to 2027. Preserve the exception for Group Medicare Advantage plans offering UCard.",
    200: "Use blank labels only. Distinguish mailing from residence and make no account changes.",
    202: "Confirm the Medicare health-plan service grievance route. Separate the member’s filing window from plan response periods and preserve expedited exceptions.",
    206: "Retrieve the original meal referral route. Preserve participant awareness and consent; staff handle submissions.",
    208: "Preserve the separate Prince William County route and limits on anonymous investigations. No disclosure, record access or submission.",
    284: "Keep the audit original read-only. An authorized reviewer maps any redacted preparer code to the original name and checks the date and reason for the addition.",
}

SHARED = [
    (1,108), (7,16), (11,29), (14,49), (112,123,167,238,281), (172,193,279), (217,280)
]

PRIVACY = ("Use synthetic cases. Check outbound query content during use, logging, backup and later sync, residual files and cross-user access within a declared boundary. "
           "Log exceptions. Compare a local control; two zeros tie. Privacy is a gate, never a compliance finding.")
COMPLETE = ("Surface candidates only. A reviewer checks the full scoped list or records an unresolved gap. Count omissions and false clearances against an independent inventory. Automated enumeration would require Extend.")

def apply(r):
    """Return an audited copy, with comparable measures explicitly labeled."""
    r = r.copy()
    n = int(r["id"][1:])
    r.update(status="Catalog", reason="", related="")
    guards = []
    if n in REVIEW:
        (r["status"], r["reason"], r["application"], r["baseline"], r["source_data"],
         r["advantage"], r["metric"], r["reject"], guard, extra) = REVIEW[n]
        guards.append(guard)
        r["refs"] = ",".join(filter(None,[r["refs"],extra]))
    if n in {106,175,282}:
        assert r["fit"] == "Direct"
        r["fit"] = "Adjacent"
    if n == 123:
        r["reject"] = "Explicit corrections are unavailable or a simpler indexed query matches accepted outcomes within the predeclared margin at lower total burden."
    if n == 190:
        r["baseline"] = "CMS uninsured/self-pay estimate timing guide and keyed lookup with a separate 0–2 business-day exception"
        r["source_data"] = "Reviewer-confirmed event and band, approved business-day count rows, source revisions and exception instructions"
    if n == 94:
        r["metric"] = "Installed and peak update bytes measured separately on the same device for equal offline property coverage"
    if n == 227:
        r["metric"] = "Seconds to verify a relevant prior proposal or document an unresolved gap after full review"
    if n == 278:
        r["metric"] = "Staff seconds per roster entry through verified match or documented unresolved gap"
    if n == 284:
        r["metric"] = "Staff seconds per addition verified against the original date, preparer name and reason"
    if n == 185:
        r["application"] = "Find the published checklist for a missing Start Video Visit button"
    if n in LIVE:
        r["application"], what = LIVE[n]
        guards.append("Record lookup time separately from successful verification of " + what + " in the live system. Keep all changes, concessions and admissions in the authorized application.")
        if n == 234:
            r["metric"] = "Seconds to find the instruction for a reported queue state and Auto send setting"
            r["advantage"] = "Relate the reported behavior to guidance about drafts, finalized forms and queued submissions for staff to check."
        if n == 239:
            r["metric"] = "Seconds to locate a dated description matching the requested duty and location"
            r["source_data"] = "Dated partner-approved role descriptions with listed duties, locations and expiry dates"
        if n == 258:
            r["metric"] = "Seconds to cite the instructions on confirmation evidence and change options"
    if n in SPECIFIC:
        guards.append(SPECIFIC[n])
    if n in INVENTORY:
        guards.append(COMPLETE)
    if r["lever"] == "Privacy":
        guards.append(PRIVACY)
    assert (n in RESOLVE) == (r["path"] == "Resolve")
    assert (n in EXTEND) == (r["path"] == "Extend")
    if n in RESOLVE:
        guards.insert(0,RESOLVE[n])
        guards.append("Separate typed prototype. Require approved keys, exact units, explicit corrections and a complete authorized snapshot. Compare an indexed table or grouped spreadsheet including preparation.")
    if n in EXTEND:
        guards.insert(0,"Additional software required. " + EXTEND[n])
        guards.append("Prefer the existing tree, log, script or validator on parity.")
    for group in SHARED:
        if n in group:
            r["related"] = ", ".join(f"M{x:03d}" for x in group if x!=n)
    if n not in REVIEW:
        # Statistics from the protocol in the corresponding sector note.
        m = r["metric"]
        if n <= 30:
            m = "Mean " + m[0].lower() + m[1:]
        elif (31 <= n <= 60 or 91 <= n <= 120 or 151 <= n <= 180 or 241 <= n <= 270) and n != 94:
            m = "Median " + m[0].lower() + m[1:]
        elif 211 <= n <= 240:
            m = "Total elapsed seconds per correct completion: " + m.split(" to ",1)[-1] if " to " in m else m
        r["metric"] = m
    r["guard"] = " ".join(guards)
    assert r["target"] == "10"
    r["target"] = "10× proposed; untested"
    return r
