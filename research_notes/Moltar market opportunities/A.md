# Moltar: equipment service and vehicle repair, M001–M030

## Which buyers and workflows have evidence?

### Takeaway

Start with **M001, rental repair history**, and **M027, compressor warranty evidence**. Both let a reviewer compare retrieved text with records that already exist. **M010, a known Cat repair's tooling list**, looks least promising. These are priorities for testing. Buyer roles are proposed interview targets; none has confirmed demand.

### Cited findings

- **Field records.** Texada's [asset history guide](https://help.texadasoftware.com/en/knowledge/knowledge/knowledge/566/view-the-work-order-history-of-an-asset-in-texada-mobile) lists internet access and describes search within an asset's orders. Its [mobile order guide](https://help.texadasoftware.com/en/knowledge/168/view-and-edit-a-work-order-in-service-management-mobile) distinguishes parts issued from parts requested. [Parker PTS](https://discover.parker.com/PTS_Mobile_APP) provides tagged-asset history and some certificates.
- **Parts counters.** [Genie](https://genielift.com/en/aerialpros/genie-parts) describes factory options and side-specific notes. [Atlas Copco](https://www.atlascopco.com/en-us/construction-equipment/online-tools/parts-online) offers mobile exploded views and downloadable books. [Briggs & Stratton](https://www.briggsandstratton.com/en-us/support/faqs/find-part-number) distinguishes diagram references from order numbers and documents type and code exceptions.
- **Dealer claims.** [Bobcat's terms, p. 2](https://shop.bobcat.com/media/wysiwyg/documents/bap0010-protection-plus-extended-warranty.pdf) request maintenance evidence for certain systems. [JLG's 2022 EMEA guide, p. 8](https://dam.jlg.com/DigizuiteCore/LegacyService/api/assetstream/72796) describes review of excess labor. [Doosan Europe's 2018 table 3, printed pp. 26–27](https://eu.develon-ce.com/media/download/1091) separates removed and installed serials, job codes and time.
- **Shop and fleet records.** [California BAR](https://www.bar.ca.gov/wir) describes documenting added work and keeping related messages together. [Tekmetric](https://support.tekmetric.com/hc/en-us/articles/4421125978391-Digital-Signatures-Declined-Jobs-Authorization-Process) already logs approvals. [Fleetio](https://help.fleetio.com/en_US/part-warranties-overview) links prior installation orders and displays retention prompts.

### Inferences

Ask each manager for recent difficult cases and routine controls. Separate known identifiers, wording mismatches, historical revisions, and missing records. `Direct` means a checked source documents the task. `Adjacent` means the proposed use adds a step beyond the related workflow. Neither establishes adoption, budget or gains. `A.psv` maps each application to the evidence in `A_sources.psv`.

### Gaps

Current product behavior at a particular shop, export rights, readable text, job frequency and the cost of maintaining a local copy need confirmation. Historical material such as the [Cummins migration note](https://partner.cummins.com/SLN-Aug2020-Story2) documents an earlier workflow. Recheck today's product, region and contract before testing.

## Where could Moltar beat the best alternative?

### Takeaway

The most useful test starts after someone confirms the asset or job. Compare the effort required to locate supporting text when the person asking and the person recording the work used different words.

### Cited findings

- **M001.** [Texada](https://help.texadasoftware.com/en/knowledge/knowledge/knowledge/566/view-the-work-order-history-of-an-asset-in-texada-mobile) supports asset identification and order search. The guide's connection prerequisite does not establish how every release behaves offline.
- **M027.** [RockAuto](https://www.rockauto.com/docs/warranty) lists particular proof requirements for some compressor lines, including GPD. [Order history](https://www.rockauto.com/help/?page=5) already supports vehicle, category and number searches.
- **M010.** Caterpillar provides [recommended tooling and searchable manuals by serial](https://cat.com/en_US/support/maintenance/sis2go-app.html) and [explicitly supports offline access after download](https://s7d2.scene7.com/is/content/Caterpillar/CM20240401-dc5ee-f0e73).

### Inferences

- **Test M001 first** where technicians have repeated visits, an authorized text history and observed connection delays. A technician can check the original order even if the new complaint uses a synonym. Remove the connection delay in a second trial to isolate retrieval value. Drop the idea if a saved keyword index wins.
- **Test M027 first** where receipts span multiple purchases and the repair order uses different names. A clerk can mark each required item against its source. Stop if most jobs have one searchable invoice, if identity depends on a scan, or if the records never existed.
- **Deprioritize M010.** A known repair already gives the technician a route to a dedicated list. Shop shorthand is the remaining hypothesis. Give SIS2GO its downloaded content and bookmarks.

### Gaps

Offline use, privacy constraints and time spent searching are site-specific hypotheses. Measure them before building. A permission to view a source does not establish permission to copy or index it.

## How should the tests fail?

### Takeaway

Each `10` is a proposed hurdle for one evidence task at equal quality. No speedup, market share, verified natural-language answer or end-to-end saving has been established.

### Cited findings

- [Moltar's experiment](../../research/colbert/experiment/README.md#did-the-answer-improve) reports wrong-subject answers and missed evidence. The [separate resolver](../../journal/moltar_synth.md#decision-contract) requires confirmed keys, approved integer records and explicit replacement links.
- **Version test:** [Toyota Rev1, p. 1](https://static.nhtsa.gov/odi/tsbs/2022/MC-10207940-9999.pdf) omits Mirai. [Rev2, p. 1](https://static.nhtsa.gov/odi/tsbs/2022/MC-10224155-9999.pdf) adds it. Both show the same original bulletin date. A sort on that date alone cannot distinguish them.
- **Missing evidence test:** [BAR's investigated case](https://www.bar.ca.gov/arsc/newsletters/newsletter/spring-2022/the-importance-of-documentation-a-repair-authorization-case-study) separates authorization for a teardown from a later replacement shown on a paid invoice. Payment alone failed to establish the added authorization.

### Inferences

1. Obtain permission for a limited, dated text export. Manually separate accounts and confirm asset, job, edition and units. Use the applicable signed terms or current OEM record. Treat images and missing documents as gaps. No OCR, vendor connector, automatic synchronization or access control is assumed.
2. For `Search`, have the reviewer inspect original passages and IDs. Keep evidence scoring in shadow. `Resolve` requires a new integration for M002 and M028: check the complete approved snapshot, including conflicts and corrections. `Extend` requires new links between part numbers, editions or estimate lines. Keep identifiers as strings.
3. Have independent reviewers label held-out cases, including lookalike serials, declined versus draft work, obsolete editions and missing proof. Counterbalance users and case order. Test the incumbent with its filters, scans and downloads, plus local exact search, synonyms and keyed tables on the same permitted records. Replay both connected and observed low-coverage conditions.
4. Time each task through human verification, correction and escalation. Include misses and timeouts under the same predefined rules. Count refresh and preparation time per case. Require **best baseline mean seconds ÷ Moltar mean seconds ≥ 10** with no worse accuracy, completeness, citation fidelity or handling of unknowns. Reject any cross-customer disclosure, unsupported decision or row-specific failure.

### Gaps

No shop pilot or field timing was available. Keep live bulletin status, parts approval, repair authorization, warranty decisions and any return to service with qualified people and the authoritative systems. An archive search can recover an old document; it cannot clear a machine or a vehicle.
