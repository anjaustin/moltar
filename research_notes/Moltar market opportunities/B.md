# M031–M060: Factory operations and industrial quality

## Which buyer, workflow and records would a pilot need?

### Takeaway

Start with manufacturing engineering and plant quality leaders who can supply reviewed text from past jobs. [B.psv](B.psv) gives the proposed buyer, competing workflow, inputs and test for each application. [B_sources.psv](B_sources.psv) lists the checked references. The buyer roles and advantages are hypotheses.

### Cited findings

- **M031–M033, assembly.** Odoo already opens work instructions, compares changed operations, keeps previous versions and lists components for the ordered variant. An immediate change can lack a recorded effective date. [Shop Floor](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/shop_floor/shop_floor_overview.html) · [Engineering change orders](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/plm/manage_changes/engineering_change_orders.html) · [Version control](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/plm/manage_changes/version_control.html) · [Variant components](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/advanced_configuration/product_variants.html)
- **M034–M037, specialized production.** A placement file can omit a footprint for several reasons. Fusion separates stock size from machine travel. Garment construction notes cover seams and trims, and manufacturers can receive named versions. Label job bags and work tickets both describe outwork. [KiCad](https://docs.kicad.org/10.0/en/pcbnew/pcbnew.html#component_placement_position_files) · [Autodesk](https://help.autodesk.com/cloudhelp/ENU/Fusion-CAM/files/MFG-REF-NC-PROGRAM-SETUP-SHEET.htm) · [Techpacker construction](https://techpacker.com/blog/manufacturing-sourcing/how-to-use-tech-packs-to-improve-garment-fit-quality-3/) · [Techpacker versions](https://helpcenter.techpacker.com/hc/en-us/articles/360033521034-How-to-create-a-techpack-version) · [Labels & Labeling](https://www.labelsandlabeling.com/label-academy/article/order-processing-and-job-management)
- **M038–M041, station handoffs.** Tulip describes shift summaries and notes linked to a reference and location. Odoo records explicit predecessors. ERPNext separates shortage requests from full transfers and can record an intermediate output at each step. [Tulip shift reporting](https://support.tulip.co/docs/shift-summary-reporter) · [Tulip order details](https://support.tulip.co/docs/order-management) · [Odoo dependencies](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/advanced_configuration/work_order_dependencies.html) · [ERPNext Job Card](https://docs.frappe.io/erpnext/job-card) · [ERPNext intermediate items](https://docs.frappe.io/erpnext/track-semi-finished-goods)
- **M042–M045, production records.** Odoo separates dispatch to a subcontractor from finished goods receipt, splits partially completed orders and records returns from dismantling surplus goods. Dynamics 365 lists scrap by job even though workers can run jobs in parallel. [Resupply](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/subcontracting/subcontracting_resupply.html) · [Backorders](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/workflows/manufacturing_backorders.html) · [Unbuild orders](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/manufacturing/workflows/unbuild_orders.html) · [Dynamics 365 floor interface](https://learn.microsoft.com/en-us/dynamics365/supply-chain/production-control/production-floor-execution-use)
- **M046–M050, materials and lineage.** AISC distinguishes contractual steel traceability levels: several pieces can share a mark. ERPNext already displays split ancestry. Tulip documents actual build history. Dynamics 365 follows linked transactions within one legal entity per trace; an identical batch number can appear on an unrelated transaction. [AISC §2.1](https://www.aisc.org/aisc/solutions-center/engineering-faqs/2-general-fabrication/) · [ERPNext Batch Split](https://docs.frappe.io/erpnext/batch-split) · [Tulip genealogy](https://support.tulip.co/docs/genealogy-and-traceability-use-case) · [Dynamics 365 item tracing](https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/trace-items-raw-materials-inventory-production-sales)
- **M051–M056, inspection records.** NIST ties traceability to measurement results and documented calibration chains. SOLIDWORKS highlights drawing changes and stores inspection methods. Techpacker separates received and final measurements. Quality systems already show received-quantity orders, measurement instructions and histories of test revisions. [NIST](https://www.nist.gov/metrology/metrological-traceability) · [SOLIDWORKS drawing updates](https://help.solidworks.com/2026/english/SWInspectionAddIn/c_balloons.htm) · [Characteristic methods](https://help.solidworks.com/2026/english/SWInspectionAddIn/t_modifying_characteristics.htm) · [Techpacker fit template](https://helpcenter.techpacker.com/hc/en-us/articles/360034827534-How-to-use-fit-template) · [Quality orders](https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/quality-orders) · [Odoo Measure](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/quality/quality_check_types/measure_check.html) · [Sample audit history](https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/quality-sample-management-audit-reports)
- **M057–M060, defect and customer evidence.** Odoo distinguishes corrective and preventive actions. Dynamics 365 links retests to issues, controls which comments appear on tags and supports customer-specific certificate exclusions. [Quality alerts](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/quality/quality_management/quality_alerts.html) · [Nonconformance management](https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/quality-management-processes) · [Customer certificates](https://learn.microsoft.com/en-us/dynamics365/supply-chain/inventory/quality-customer-specific-coa)

### Inferences

Use **Direct** where the source documents the task and **Adjacent** where it documents related functions. The adjacent cases are investigating placement omissions (M034), finding a note behind a handoff summary (M038), joining company traces (M050), finding recurrence across differing defect descriptions (M057) and explaining a missing certificate entry (M060). These labels assess documentation, independent of implementation effort.

### Gaps

No site has supplied an approved export, purchasing authority, terminology list, data access policy or task timings for these tests. Confirm who can fund a pilot and who owns approval of each record type. Exclude any case that relies on an image, a physical mark alone or a missing identifier.

## What advantage can Moltar actually test?

### Takeaway

Test whether a person can get from shop language to the right source passage faster. Keep historical record lookup separate from decisions to start work, change instructions, accept goods, certify results or release stock. All proposed uses are read-only.

### Cited findings

- The Android experiment ranks text. Evidence scores are uncalibrated, and filtering dropped supported answers on new wording. Even with the answer in a selected passage, generated values sometimes belonged to another subject. [Moltar evidence experiment](../../research/colbert/experiment/README.md)
- The standalone resolver checks one confirmed key against a supplied revision, follows explicit replacements and returns matching source IDs or an unresolved outcome. It has a fixed set of units and integer values. Its digest checks content identity; source completeness must be established separately. [Moltar synthesis](../../journal/moltar_synth.md) · [Reference implementation](../../journal/moltar_resolve.go)

### Inferences

- **Search:** Manually select the permitted product or work packet. Prepare short text records that repeat the source ID, status, revision, field name and object ID. A person opens the originals and checks applicability. Keep evidence scoring in shadow mode, where it does not filter results. Treat missing matches as unresolved.
- **Resolve:** M040, M045 and M054 use only recorded whole-piece counts. A trusted publisher would map each line or job and its scope to a `count` key in `each`, attach source references and identify explicit corrections. A person confirms the question and cutoff. Conflicting active values must remain visible. No quantities are inferred, totaled or calculated.
- **Extend:** M034 and M060 need explicit file comparisons and exclusion rules. M043, M047, M048 and M050 need validated links and traversal across records. A matching name, number or suffix cannot prove a link. Benchmark a small database query or comparison script before building these extensions.

### Gaps

The trial assumes authorized text preparation. It gives no credit for OCR, diagram interpretation, live system connectors, automatic revision selection, verified natural language, access controls or synchronization. Check whether a plant can publish a usable packet, revoke obsolete copies and permit the device on site. Measure preparation and refresh effort separately.

## Which pilots merit a test, and when should they lose?

### Takeaway

Prioritize **M032** and **M057**. Both can start with past records, human judgments and text retrieval. Use **M045** as a weak comparison case.

### Cited findings

- Odoo keeps proposed edits separate from applied changes and shows historical operations. It also stores preventive actions separately from immediate corrections. [Change comparison](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/plm/manage_changes/engineering_change_orders.html) · [Revision history](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/plm/manage_changes/version_control.html) · [Quality alert fields](https://www.odoo.com/documentation/19.0/applications/inventory_and_mrp/quality/quality_management/quality_alerts.html)
- The Dynamics 365 All jobs tab already displays the job, order, operation, scrapped quantity and unit. [Worker interface](https://learn.microsoft.com/en-us/dynamics365/supply-chain/production-control/production-floor-execution-use)

### Inferences

1. **M032 — assembly change history.** Ask an engineer to find the applied change behind an operator's old name for a step. Include a later proposal, a similar product and an immediate change with no recorded date. Require the applied change ID and cited step, or an explicit unresolved response if the release cannot be established. Compare against Odoo history, its comparison view and keyword search on the same text. The opportunity is finding the right revision when the operator lacks the change number. Drop it if any proposed wording is cited as released.
2. **M057 — recurring defects.** Give quality reviewers a new description such as “edge lifting” and historical alerts using other wording. Include a similar symptom on a different part and a record with corrective action only. Require a previously reviewed alert ID and its actual prevention field, or a correct finding that the packet lacks one. Compare with tags, problem codes and keyword search. Drop it if reviewers confuse a one-time correction with prevention. Prior actions establish what was recorded; their suitability for a new issue remains a human judgment.
3. **M045 — weak case.** Give both teams the job ID and cutoff. Compare the visible scrap column with a confirmed count lookup, including the time to select the job and revision. A direct field has little vocabulary ambiguity. Reject if the screen wins or publication cannot meet the cutoff.

**Test rule for every row:** Use matched, held-out questions and rotate which tool each participant sees first. Compare against the fastest applicable existing workflow, including saved filters and basic local text search. Start the clock with the same question and stop at a human-checked citation or a correct unresolved finding. Count wrong and unfinished attempts at a predeclared timeout and report them separately. Require equal or better correctness, citation completeness and answerable-case coverage, with no extra unsupported claims. For lineage require the full expected set and all connecting records. Divide baseline median seconds by trial median seconds. A ratio below **10** fails, as does the row's specific rejection condition. The target is a test hurdle only.

### Gaps

No pilot has run. The cited material establishes workflows and comparison tools. It does not establish a performance multiple, economic return, buyer demand or market position. A favorable lookup result would still need to cover preparation, publication, review and refresh costs.
