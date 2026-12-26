# M091–M120: Design, construction, property and facilities

## Which construction workflows merit a test?

### Takeaway

**First choice: M098, references for a request for information (RFI).** Test a real field question where the same product has different names in the sheet note, specification and submittal. A reviewer can judge the proposed references against the issued records.

### Cited findings

- AIA's G716 instructions ask the sender to identify documents reviewed. A request or reply does not authorize additional cost or time. [AIA Contract Documents](https://help.aiacontracts.com/hc/en-us/articles/1500009325281-instructions-g716-2004-request-for-information-rfi)
- Procore lets users [search drawing titles and filter issue sets](https://v2.support.procore.com/product-manuals/drawings-project/tutorials/search-for-and-filter-drawings), [export revision and date fields](https://v2.support.procore.com/product-manuals/drawings-project/tutorials/export-the-drawings-log-to-pdf-csv) and [overlay drawing versions](https://v2.support.procore.com/product-manuals/drawings-project/tutorials/compare-drawing-revisions). Fieldwire searches downloaded vector plan text offline, including room numbers and callouts. [Fieldwire](https://help.fieldwire.com/hc/en-us/articles/4403485560859-Introduction-to-Plan-Text-Search)
- Dalux documents [offline drawings and 3D downloads](https://support.dalux.com/hc/en-us/articles/28263982197276-Use-Dalux-mobile-app-in-offline-mode) and [element properties and filters](https://www.dalux.com/products/bim-viewer/). NBS describes [coded schedules linking models and specifications](https://www.thenbs.com/knowledge/summary-schedules-in-nbs-chorus) and [responsibility, workmanship and substitution clauses](https://www.thenbs.com/knowledge/five-practical-tips-on-coordinating-project-information-and-specifications).
- Procore supports [specification comparisons](https://v2.support.procore.com/product-manuals/specifications-project/tutorials/compare-specifications/), [AI-assisted warranty submittal discovery on eligible accounts](https://v2.support.procore.com/product-manuals/specifications-project/tutorials/submittal-builder-with-ai-generate-submittals-from-specifications/), [revision, response and delivery records](https://v2.support.procore.com/product-manuals/submittals-project/tutorials/view-a-submittal) and [punch item search](https://v2.support.procore.com/product-manuals/punch-list-project/tutorials/search-and-filter-the-punch-list/).
- The commissioning guide describes issue rationale across minutes and reports, completed training forms and seasonal test records. Pype Closeout already compiles a hyperlinked, indexed turnover file. [WBDG Commissioning Committee](https://legacy.wbdg.org/building-commissioning/commissioning-documents) · [Autodesk](https://construction.autodesk.com/tools/closeout/)

### Inferences

- For M098, let project engineers assemble citations using each tool. Include known sheet numbers, unknown trade terms and questions with incomplete records. Reject the case if the incumbent's links or exact search do as well.
- **Weakest: M094, looking up a BIM property.** A filtered schedule may occupy fewer bytes than a model-backed index. A worker who needs to select an object in 3D still needs the viewer. Count the full installation, weights, index and offline files for each alternative.

### Gaps

The frequency of vocabulary mismatches, permission to reuse text, availability of current exports and completeness of project cross-references need field checks. A drawing log can identify an issue. Any review of geometry, images or physical work stays with the user.

## Which service and property workflows merit a test?

### Takeaway

**Second choice: M106, preparing a service request without a connection.** Test whether operators can retrieve the right observation prompts for an unfamiliar machine and write a complete request. Keep the task to reporting symptoms.

### Cited findings

- MaintainX requires connectivity for its operator troubleshooting conversation and allows a regular request offline. It also [caches work orders](https://help.getmaintainx.com/offline-mode). That online restriction is specific to [operator troubleshooting](https://help.getmaintainx.com/request-troubleshooting-for-operators).
- MaintainX already offers [manual answers linked to pages](https://help.getmaintainx.com/search-asset-manuals-with-maintainx-assist), [asset history and movement records](https://help.getmaintainx.com/about-assets), [detailed procedure exports](https://help.getmaintainx.com/export-work-order-data), [location-specific inventory](https://help.getmaintainx.com/multi-location-parts), [historical counts](https://help.getmaintainx.com/view-cycle-count-data) and [vendor links by location](https://help.getmaintainx.com/about-vendors).
- JD Edwards tracks [option notice responsibility and source paragraphs](https://docs.oracle.com/en/applications/jd-edwards/asset-lifecycle/9.2/eoarm/entering-legal-clause-information.html), [tenant improvement and parking logs](https://docs.oracle.com/en/applications/jd-edwards/asset-lifecycle/9.2/eoarm/understanding-log-standards.html), [expense exclusions](https://docs.oracle.com/en/applications/jd-edwards/asset-lifecycle/9.2/eoarm/understanding-tenant-exclusion-rules.html) and [dated rent rolls](https://docs.oracle.com/en/applications/jd-edwards/asset-lifecycle/9.2/eoarm/tenant-and-lease-reports.html).
- Buildium recommends comparing the same checklist items at both visits. Condo Control shows pricing and deposits on the amenity booking page. [Buildium](https://www.buildium.com/blog/property-management-rental-inspection-checklist-core/) · [Condo Control](https://support.condocontrol.com/hc/en-us/articles/4411194992539-Amenity-Bookings-Booking-and-Approving-Amenities-Video-Guide)

### Inferences

For M106, give both groups the same approved field prompts. Time a complete draft with local checklist search and ordinary offline intake as controls. Also run connected cases against the operator assistant. Count every required observation. Stop if a short form performs as well. Exclude diagnosis, repair instructions and automatic submission.

### Gaps

Actual connectivity patterns, intake omissions, authorization for local copies and the availability of signed lease exhibits remain unknown. A dated record cannot establish present stock, current whereabouts, entitlement or a live reservation. Staff must check the system of record before acting.

## How should the claims be tested?

### Takeaway

Every `10` is a proposed test hurdle. No speedup, savings, market size or demand has been measured here. [D.psv](D.psv) links each case to checked sources in [D_sources.psv](D_sources.psv).

### Cited findings

- Moltar's passage scores are experimental. On new wording, filtering also discarded valid evidence. [Evidence experiment](../../research/colbert/experiment/README.md)
- The separate resolver needs a confirmed key and complete approved snapshot with explicit replacements. It can return conflicts and unknowns. The prototype includes integer `count` in `each`. [Resolver design](../../journal/moltar_synth.md) · [Reference implementation](../../journal/moltar_resolve.go)

### Inferences

- **Search:** supply authorized, pre-extracted text with source IDs and revisions. A person checks originals. **Resolve:** M112 and M118 need a trusted import, explicit scope, complete integer records and prototype integration. Distinguish event, location, unit and revision. **Extend:** M093 needs exhaustive old-number matching over supplied text. Ranked passages cannot certify completeness.
- **Direct** means the underlying task is documented. **Adjacent** means a source covers the related records or workflow only. Neither label validates a buyer's demand or a Moltar advantage.
- Pair identical cases and source versions. Compare trained users against the strongest available vendor feature and local exact search with aliases, filters, joins and bookmarks. Include connected and disconnected conditions where relevant. Charge preparation, refresh and correction time to the tested batch. Count failed lookups and rework. Report median time per case or total installed bytes for M094.
- Require equal task coverage, reference accuracy, correct revision and scope, and handling of missing or conflicting records. Reject any quality loss, unauthorized disclosure, row-specific failure or baseline-to-candidate ratio below 10. Keep live visual assessment, OCR, automated approvals and integrations outside the search tests.

### Gaps

No project or tenancy corpus, participant timings, mobile storage comparison or access-control review was available for these trials. Confirm source rights and refresh procedures before putting any private records on a device.
