# M211–M240: Learning and culture, civic and nonprofit services

## Which opportunities merit a pilot?

### Takeaway

Start with **M218, oral-history excerpts**, and **M229, municipal data definitions**. Both let an independent reviewer check a specific passage even when the person asking uses different words. **M215, offline encyclopedia lookup**, is the likely loser: give Kiwix its full search tools in the comparison.

### Cited Findings

- OHMS already connects words to moments in recordings and exports time-coded text. NYC Open Data teaches users to check what each row represents, then look up column meanings and limitations in separate documentation. These supply concrete reference points for scoring a pilot. [OHMS](https://www.oralhistoryonline.org/) · [NYC Open Data](https://www.nyc.gov/opendata/get-started/user-guides/open-data-101)
- Kiwix Reader opens offline archives on Android. Kiwix documents title suggestions and in-page find, and its local server offers full-text search. [Reader](https://get.kiwix.org/en/solutions/applications/kiwix-reader/) · [Features](https://wiki.kiwix.org/wiki/Features) · [Server](https://get.kiwix.org/en/solutions/applications/kiwix-server/)
- Moltar's filter missed supporting passages on new wording. Its independent resolver requires a confirmed key and a complete approved snapshot. The prototype supports integer counts. [Evidence experiment](../../research/colbert/experiment/README.md) · [Decision contract](../../journal/moltar_synth.md) · [Resolver units](../../journal/moltar_resolve.go)

### Inferences

- **M218 pilot:** Ask archivists to mark the relevant speaker and first useful time marker for real reference questions. Hold out entire interviews. Include paraphrases, exact quotations, similar incidents in different interviews and questions only the interviewer mentions. Compare OHMS word and index search with local passage ranking. Reject any apparent gain that depends on confusing speakers or omitting verification.
- **M229 pilot:** Use released dictionaries for civic events and cultural programs where available. Ask staff to identify the unit of a row, the column and its caveat from a resident's wording. Include repeated field names, prior releases and missing definitions. Compare with the portal and exact search in a combined local dictionary. Reject if a simple combined index ties or the wrong release changes the meaning.
- **M215 control:** Mix named topics and forgotten titles in their observed proportions. Use identical encyclopedia editions and measure device storage as well as time. A narrower corpus cannot earn a win by dropping articles. Offline access alone gives no reason to replace Kiwix.
- Every `10` in H.psv is a **test hurdle**. For each task, compare total elapsed seconds per correct completion with the strongest available alternative, including local exact search over the same text. Alternate tool order across users and equivalent held-out tasks. Include setup, updates, review, retries and failed attempts across the measured workload. Require baseline time divided by Moltar time to reach 10 at equal or better accuracy, coverage and correct handling of missing evidence. Stop on the row's specific failure even if time improves.

### Gaps

Buyer roles, corpus access, query mixes and advantages are hypotheses. No deployment, savings, willingness to pay or measured advantage is established here. Test device capacity, permissions, refresh procedures and accessibility before taking a local collection into the field.

## Which learning and culture workflows have a documented alternative?

### Takeaway

Use the existing catalogs, tables and help pages as controls. A reader who knows a title, code or gesture name may finish with one exact lookup.

### Cited Findings

- **M211–M214:** Kolibri already filters installed resources by activity and level. California lists standards and course notes. Purdue distinguishes datasets from graphics. The National Archives offers different levels and questions about audience and persuasion. [Kolibri lessons](https://kolibri.readthedocs.io/en/latest/coach/lessons.html) · [Offline platform](https://learningequality.org/kolibri/about-kolibri/) · [California](https://www2.cde.ca.gov/cacs/math) · [Purdue OWL](https://owl.purdue.edu/owl/research_and_citation/apa_style/apa_formatting_and_style_guide/reference_list_electronic_sources.html) · [Worksheets](https://www.archives.gov/education/lessons/worksheets) · [Poster prompts](https://www.archives.gov/education/lessons/worksheets/analyze-a-poster-intermediate)
- **M216–M217:** NoveList provides appeal terms and read-alikes. UNLV shows how collection-level context and the inventory lead to a box request. [NoveList Plus](https://about.ebsco.com/novelist/products/novelist-plus) · [UNLV finding aids](https://www.library.unlv.edu/help-support/tutorial-videos/finding-aids-the-key-to-research-in-special-collections)
- **M219–M221:** Getty supplies structured catalog terms. Chicago publishes a changes feed with a prior provenance value, an artwork lookup and a tour text explaining what Cole changed in a landscape. [Getty](https://www.getty.edu/research-conservation/tools-databases/vocabularies/) · [Changes](https://api.artic.edu/docs/) · [Museum app](https://www.artic.edu/visit/mobile-app-audio-tours) · [Tour script](https://www.artic.edu/highlights/10/visions-of-america)
- **M222–M225:** Libby distinguishes streamed and downloaded items. TalkBack tables vary by device and version. Bookshare documents compatible formats. Classroom distinguishes copying a class from reusing an individual post. [Libby states](https://help.libbyapp.com/en-us/6022.htm) · [Troubleshooting](https://help.libbyapp.com/en-us/6113.htm) · [TalkBack](https://support.google.com/accessibility/android/answer/6151827?hl=en) · [Bookshare](https://www.bookshare.org/help-and-learning-articles/what-format-are-bookshare-books-available-in) · [Class copy](https://support.google.com/edu/classroom/answer/9093680?hl=en) · [Post reuse](https://support.google.com/edu/classroom/answer/6272593?hl=en)

### Inferences

For M217, preserve collection and series labels on every inventory entry. For M220, let the editor compare dated descriptions without drawing conclusions about ownership. For M222–M225, ask the operator to confirm device, edition or operation first.

### Gaps

The pages establish available alternatives. Rights to republish scripts, catalogs, transcripts or vendor guidance need separate confirmation. Use approved text exports only. No scanning, transcription, device inspection or product connector is assumed.

## Where could civic and nonprofit staff use the evidence?

### Takeaway

Limit the pilots to staff reference and administrative review. Keep publication, submissions, correspondence and all decisions with the responsible organization.

### Cited Findings

- **M226–M228:** Seattle exposes minutes and searchable records, Decidim already compares proposals, and New York routes invitations and written greetings through separate forms. [Seattle clerk](https://seattle.legistar.com/) · [Record search](https://seattle.legistar.com/Legislation.aspx) · [Decidim](https://docs.decidim.org/en/develop/features/general-description.html) · [Mayor's office](https://www.nyc.gov/mayors-office/contact-the-mayor)
- **M230–M232:** Seattle labels budget releases separately. Manhattan asks for a signup link when an event requires an RSVP. W3C provides a context-based image text decision tree. [Proposed](https://www.seattle.gov/city-budget-office/budget-archives/2026-proposed-budget) · [Adopted](https://www.seattle.gov/city-budget-office/budget-archives/2026-adopted-budget) · [Submission form](https://www.manhattanbp.nyc.gov/connect/events/submit-an-event/) · [W3C](https://www.w3.org/WAI/tutorials/images/decision-tree/)
- **M233–M236:** KoboToolbox offers manual and AI-assisted coding with human verification. KoboCollect documents offline states. IATI publishes sector definitions, and ALNAP provides evaluation discovery. [Coding](https://support.kobotoolbox.org/qualitative_analysis.html) · [Offline collection](https://support.kobotoolbox.org/data_collection_kobocollect.html) · [IATI codes](https://iatistandard.org/en/iati-standard/203/codelists/sector/) · [Sector field](https://iatistandard.org/en/iati-standard/203/activity-standard/iati-activities/iati-activity/sector/) · [ALNAP HELP](https://alnap.org/about-library/about-the-help-library/)
- **M237–M240:** CiviCRM supports reusable letters and counts that exclude some roles. Idealist searches volunteer duties and locations. Rapid Fund instructions distinguish reporting systems and describe goals, metrics and lessons. [Letters](https://docs.civicrm.org/user/en/latest/contributions/manual-receipts-and-thank-yous/) · [Counts](https://docs.civicrm.org/user/en/latest/events/keeping-track-of-events-and-participants/) · [Idealist](https://www.idealist.org/en/volunteer-opportunities) · [Rapid Fund](https://meta.wikimedia.org/wiki/Grants:Project/Rapid/Report)

### Inferences

`Search` means a person inspects retrieved text. `Extend` at M231 requires a new check against form fields; test simple rules first. `Resolve` at M238 requires a trusted import and two explicit revision requests. Staff supply approved counts and role definitions, then inspect both results. Keep personal records out of the index and test only routine, de-identified administrative examples.

### Gaps

`Direct` identifies a documented task. `Adjacent` marks a related tool or input where the proposed staff activity still needs confirmation. In particular, the Seattle indexes document the two releases, and the CiviCRM guide explains participant counts; neither establishes demand for cross-version comparisons. [Seattle releases](https://www.seattle.gov/city-budget-office/budget-archives/2026-adopted-budget) · [CiviCRM counts](https://docs.civicrm.org/user/en/latest/events/keeping-track-of-events-and-participants/)
