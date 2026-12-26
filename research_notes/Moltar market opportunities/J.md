# Professional services: M271–M285

## What can a local evidence system reasonably offer?

### Takeaway
Test whether a person can identify the right source when a name, heading or description changes. Keep every consequential action in the existing professional workflow.

### Cited Findings
- Moltar ranks text locally. Its experimental support scores are uncalibrated, and filtering lost supported answers on new wording. The experiment covers a narrow set of English quantity questions. [Evidence experiment](../../research/colbert/experiment/README.md)
- The standalone resolver uses an explicit subject, relation, scope, unit and approved revision. It checks all matching active facts and follows explicit replacement links. Its count relation uses integer units of `each`. [Design and limitations](../../journal/moltar_synth.md) · [Reference implementation](../../journal/moltar_resolve.go)

### Inferences
- For **Search**, prepare text externally, retain source and page or row IDs in the text, and restrict each index to an authorised snapshot. Have a person inspect original passages. A search miss requires ordinary review. No OCR, automated imports, system connections, verified prose or completeness checks are assumed.
- For **M281 Resolve**, use a confirmed transfer ID, `count`, a scope limited to approved standard cartons, and `each`. Supply a complete trusted snapshot, including explicit corrections. Preserve conflicts for staff. Any received quantity belongs to a separate scope. This requires integration.
- Pilot on public or synthetic material. For later trials, require explicit permission for a managed device and minimise source fields. Exclude privileged material, personal identifiers, bank instructions and unrestricted workpapers. No legal advice, filings, investment decisions, coverage interpretations, claim settlements, record disposal or audit opinions.

### Gaps
Device permissions, text export rights, revision freshness, local deletion controls, workload size and the incidence of difficult cases need buyer validation. Treat each buyer and proposed advantage as a hypothesis. No productivity gain or market share has been measured.

## Which tasks and competing workflows are documented?

### Takeaway
Direct means a source describes the task. Adjacent means it describes the surrounding work and the proposed step still needs confirmation. Neither label establishes a competitive advantage.

### Cited Findings
- **M271.** The Northern District of California identifies confused service events and directs filers to its search and index. Filing itself requires a connected computer. [J01: troubleshooting](https://cand.uscourts.gov/cases-e-filing/cmecf-information/cmecf-support-troubleshooting) · [J02: event index](https://cand.uscourts.gov/cases-e-filing/cmecf-information/e-filing-case-documents)
- **M272.** The judiciary describes separate additions and a revised paginated bundle, subject to court directions. Bundledocs already supplies searchable text, links and bookmarks. [J03: court guidance](https://www.judiciary.uk/general-guidance-on-electronic-court-bundles) · [J04: indexing](https://www.bundledocs.com/document-indexing)
- **M273.** Litera describes tracing a changed term through checklists and signature packages, plus document comparison and signature templates. [J05: closing workflow](https://www.litera.com/blog/one-change-can-put-every-deal-document-risk-connected-workflows-help-keep-them-aligned)
- **M274.** Canoe describes changing sets of investment rows on capital calls and source-document tracing in a partner platform preview. [J06: extraction](https://canoeintelligence.com/behind-the-release-our-product-team-talks-canoe-ai-hybrid-extraction/) · [J07: source links](https://canoeintelligence.com/behind-the-scenes-how-a-250b-asset-manager-and-leading-advisors-are-rethinking-alts-infrastructure/)
- **M275.** ILPA publishes redlined definitions and comparisons between its 2016 and updated private equity reporting templates. [J08: ILPA reporting](https://ilpa.org/industry-guidance/templates-standards-model-documents/ilpa-templates-hub/ilpa-reporting-template/)
- **M276.** DiligenceVault describes a replaced administrator as a stale-answer example, along with entity mapping, expiry controls and citations. [J09: questionnaire library](https://diligencevault.com/the-value-of-a-content-library-in-the-age-of-ai/)
- **M277.** Chubb Thailand lists damaged cargo reports, surveys and packing lists for cargo claims. [J10: cargo documentation](https://www.chubb.com/th-en/customer-service/ace-ina-overseas-insurance.html)
- **M278.** Vertafore describes reviewing certificate holders at renewal using a report with customer, issue date, description and holder fields. [J11: AMS360](https://help.vertafore.com/AMS360/content/reports/csreportcertholders.htm)
- **M279.** Lloyd’s provides separate premium and claims reporting templates. VIPR specifically addresses mapping reports with multiple header rows. [J12: reporting standards](https://www.lloyds.com/market-resources/delegated-authorities/market-knowledge/reporting-standards) · [J13: Intrali](https://faq.viprsolutions.com/vipr-intrali-faqs)
- **M280.** Iron Mountain UAE describes barcode and description search and report exports. Its US counterpart documents specialist searches caused by limited order metadata. These are distinct regional examples. [J14: UAE portal](https://www.ironmountain.com/en-ae/support/how-it-works) · [J15: US service](https://www.ironmountain.com/support/how-it-works/resources/additional-services)
- **M281.** NARA describes the transfer identifier, standard-box total and inclusive range on SF 135 and the return of requests for clarification. [J16: transfer instructions](https://www.archives.gov/frc/records-transfer)
- **M282.** AtoM’s description import can create a new creator record when the authorised name has no exact match. Repository and history also affect linking. [J17: import matching, especially scenario 5](https://www.accesstomemory.org/en/docs/2.10/user-manual/import-export/csv-import/#attempting-to-match-to-existing-authority-records-on-import)
- **M283.** Suralink describes checking uploads against requests and gives an example of a receivables schedule whose filename and reporting period disagree. Reviewers decide acceptance. [J18: prescreening](https://www.suralink.com/blog/ai-document-prescreening-audit-bottlenecks)
- **M284.** AS 1215 describes inspection of workpapers and identifies date, preparer and reason as metadata for subsequent additions. [J19: paragraphs .03 and .16](https://pcaobus.org/oversight/standards/auditing-standards/details/AS1215)
- **M285.** ACCA describes tracing stock to sheets and sheets to stock. KPMG Brasil documents an internal phone app supporting offline counts and barcode capture. [J20: stock tracing](https://www.accaglobal.com/gb/en/technical-activities/uk-tech/in-practice-ezine-archive/in-practice-archive-2024/April/Audit-evidence-when-is-enough-enough.html) · [J21: existing app, Portuguese](https://kpmg.com/br/pt/services/audit/audit-innovation/inventory-app.html)

### Inferences
Test the four Adjacent steps explicitly: tracing a local project alias to a call row (M274), pairing a damage note to a packing line (M277), reconciling approved corrections for a records contractor (M281), and catching a schedule mismatch on the preparer’s side before upload (M283). Regional, firm-specific and product examples only establish comparisons in their stated settings.

### Gaps
The sources do not establish the frequency of alias errors, disconnected visits, unreadable codes or disputed corrections. Confirm that firms can supply the proposed fields and that precise identifiers, existing source links or current templates do not already solve the task.

## Which applications deserve the first tests, and what would rule them out?

### Takeaway
Prioritise **M282** and **M283**. Deprioritise **M276**. The strongest challenges come from inexpensive exact checks and capabilities already in the buyer’s workflow.

### Cited Findings
- AtoM documents a specific name-matching failure mode that can be reproduced with fictional corporate histories. [J17](https://www.accesstomemory.org/en/docs/2.10/user-manual/import-export/csv-import/#attempting-to-match-to-existing-authority-records-on-import)
- Suralink describes checking content at upload, while DiligenceVault describes managing approval dates and citations directly in the content library. [J18](https://www.suralink.com/blog/ai-document-prescreening-audit-bottlenecks) · [J09](https://diligencevault.com/the-value-of-a-content-library-in-the-age-of-ai/)

### Inferences
- **Best: M282.** Test exact names, historical aliases, unrelated bodies with similar names, and predecessors that must remain distinct. Have an archivist label each link or new record. The unambiguous test is whether history helps beyond normalised names and fuzzy matching at equal link accuracy.
- **Best: M283.** The release boundary is measurable. Use fictional reports with convincing filenames, wrong internal periods, sibling entities and valid controls. Count mismatched files crossing that boundary. Require the same correct submissions by the same deadline and no extra review burden. Reject if local exact header rules already prevent the errors.
- **Weak: M276.** A maintained library already offers the central controls. A separate offline copy creates refresh work and risks stale names. Only test if buyers demonstrate a material disconnected review workload.
- **Common test:** Give both arms the same permitted information and a fixed mix of routine cases, exceptions and missing evidence. Compare against the best available incumbent and a local exact-search control with filters, aliases or a simple formula. Randomise order across matched batches. For time measures, divide total seconds including preparation, refresh, checking, failed attempts, fallback and rework by the same number of adjudicated tasks. Count network waits only where elapsed time is specified. Report the exception subset separately from the full workload.
- **Decision rule:** Require equal completion, source accuracy, scope, version and handling of unknowns. Reject unsafe matches. For every row the **10× test** is `10 × Moltar metric ≤ best baseline metric`, with a positive baseline and the row’s rejection conditions also satisfied. A zero-error baseline leaves no improvement to claim. No forecast follows from the threshold.

### Gaps
These are proposed comparisons. No production records, commercial systems or field trials were used. A win on a rare exception would still need a workload-wide test before making an economic case.
