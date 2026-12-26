# M061–M090: Electricity, renewables, water and telecom

## 1. Which buyers and workflows warrant a pilot?

### Takeaway

Start with **M090, E-Rate supplemental fees**, and **M075, renewable energy certificate ownership**. Both have a specific deliverable a reviewer can check: a supporting contract page or an explicit finding that the available documents do not establish the claim. The strongest evidence for that workflow comes from [USAC, slides 44–45](https://www.usac.org/wp-content/uploads/E-Rate-Invoicing-2026-Final.pdf#page=44) and [EPA's contract guidance](https://www.epa.gov/green-power-markets/double-counting).

### Cited Findings

- **M090.** USAC describes separately billed charges that may be unclear on an approved Form 471. Its example calls for the specific contract page supporting the charge. It also describes manual invoice review and insufficient documentation as a possible reason for denial. [USAC training, slides 44–45, 48 and 52](https://www.usac.org/wp-content/uploads/E-Rate-Invoicing-2026-Final.pdf#page=44). Service providers already have official invoicing and status tools. [USAC provider process](https://www.usac.org/e-rate/service-providers/step-5-invoicing/)
- **M075.** A site owner can sell the renewable energy certificates (RECs) associated with its solar generation. EPA advises checking ownership, exclusivity, term and possible competing uses, and separately establishing retirement before a renewable energy claim. [EPA, Double Counting](https://www.epa.gov/green-power-markets/double-counting)
- **Weak: M087.** Verizon publishes compact tables keyed by equipment model and customer group, with a separate legacy Frontier schedule. [Fios return FAQ](https://www.verizon.com/support/residential/equipment-return/). Moltar's standalone reference accepts integer US cents for a confirmed price key and returns IDs or an unresolved outcome. [Reference code](../../journal/moltar_resolve.go)

### Inferences

- **M090:** Ask a provider's revenue assurance director to test one funding request at a time. Include fees with different invoice and contract names, a superseded schedule, two near-identical customer contracts and a genuinely unsupported fee. The reviewer should return a page and the corresponding line, or explain what evidence is absent. Compare with exact search using the provider's own fee aliases. Reject if the existing index works as well or if controlling documents cannot be scoped reliably.
- **M075:** Ask a corporate renewable procurement director to test one deal at a time. Include language reserving attributes to the seller, a later amendment, an exclusion and a silent agreement. A human checks all controlling text. Separate the ownership question from evidence of retirement. Compare with the buyer's contract management system, tags and local full-text search. Reject if clause tagging already solves this or the redacted text loses the parties' roles.
- **M087:** Use this as a negative control. A two-key local table can return a value and citation. Typed conflict handling would need to justify both import work and added lookup time. Limit the test to published, fixed charges. No individual bill determination.

### Gaps

Buyer titles throughout `C.psv` are proposed budget owners. Procurement authority, actual query mix, contract availability, permission to carry records on Android, network conditions, incumbent performance and willingness to pay remain unverified. The two strongest opportunities depend on access to approved text that public program pages cannot supply.

## 2. What do the primary sources support, and where can a lookup mislead?

### Takeaway

Require the reviewer to select the program, date and customer class before searching. Two useful tests are a real disagreement over partial-year billing in Oregon and overlapping phone promotions with similar descriptions. [Oregon subscriber page](https://www.oregoncsp.org/resources/what-to-expect-after-signing-a-contract/), [program manual §6.3.6](https://www.oregoncsp.org/wp-content/uploads/2026/06/Spring-2026-PIM-Approved-05.27.2026.pdf#page=73), [T-Mobile archive](https://www.t-mobile.com/offers/promotionaloffers-2025)

### Cited Findings

- **M061–M062:** SCE shows supply and delivery on one bill. Generation questions go to the aggregator. Return choices change after the first 60 days; the later choices have different timing and pricing. [Bill legend](https://www.sce.com/customer-service-center/help-center/rate-plans-pricing/community-choice-aggregator/how-to-read-cca-bill), [enrollment and return terms](https://www.sce.com/customer-service-center/community-choice-aggregation)
- **M063–M066:** California distinguishes credits before annual settlement from net surplus compensation and treats residential and nonresidential virtual billing differently. Its guide page identifies a version 4 cutoff for contracts signed on or after December 15, 2026, and lists official translations. Its complaint directory distinguishes contractor complaints from unresolved utility issues. [Tariff comparison](https://www.cpuc.ca.gov/industries-and-topics/electrical-energy/demand-side-management/customer-generation/net-energy-metering-and-net-billing), [virtual billing](https://www.cpuc.ca.gov/industries-and-topics/electrical-energy/demand-side-management/customer-generation/virtual-net-metering), [guide editions](https://www.cpuc.ca.gov/industries-and-topics/electrical-energy/demand-side-management/customer-generation/california-solar-consumer-protection-guide), [complaints](https://www.cpuc.ca.gov/industries-and-topics/electrical-energy/demand-side-management/customer-generation/resources-for-solar-customers)
- **M067–M070:** Oregon distinguishes voluntary green products from its restricted green tariff case. Its FAQ directs customers to cancellation terms. The approved manual prohibits residential termination fees for contracts signed after May 2026 and separately addresses low-income participants. A skipped month followed by two credits can reflect billing cycles. [FAQ](https://www.oregoncsp.org/faq/), [manual p. 40](https://www.oregoncsp.org/wp-content/uploads/2026/06/Spring-2026-PIM-Approved-05.27.2026.pdf#page=40), [cycle guide](https://www.oregoncsp.org/resources/aligning-your-bill-cycle-with-community-solar-credits-fees/)
- **M070 discrepancy:** The subscriber page describes prorating based on the subscription start. The manual explicitly excludes partial-year histories from annual reconciliation and addresses prior unreconciled activity after re-enrollment. [Subscriber guidance, Risk of Oversubscription](https://www.oregoncsp.org/resources/what-to-expect-after-signing-a-contract/), [manual pp. 73–74](https://www.oregoncsp.org/wp-content/uploads/2026/06/Spring-2026-PIM-Approved-05.27.2026.pdf#page=73). Escalate this discrepancy to the program owner.
- **M071–M074:** Portland General Electric lists similar charger names with different entry dates, a vehicle qualification route, seasonal reward criteria, and a separate first-year pricing protection comparison. California's annual power labels distinguish portfolios and reporting years for emissions claims. [Product list](https://portlandgeneral.com/charge-faster), [rebates and rewards](https://portlandgeneral.com/energy-choices/electric-vehicles-charging/charging-your-ev/charging-your-ev-at-home), [pricing tools](https://portlandgeneral.com/about/info/pricing-plans/time-of-day/), [California Energy Commission](https://www.energy.ca.gov/programs-and-topics/programs/power-source-disclosure-program/power-content-label)
- **M076–M079:** Philadelphia separates tenant and occupant forms. Its assistance application distinguishes support statements from no-income declarations. Ordinary bill disputes follow review stages; stormwater reallocations have their own Form A-1. [Nonowners](https://www.phila.gov/2026-05-19-get-water-service-in-your-name-even-if-you-dont-own-the-property/), [assistance checklist](https://www.phila.gov/services/water-gas-utilities/pay-or-dispute-a-water-bill/water-bill-customer-assistance/), [ordinary disputes](https://www.phila.gov/services/payments-assistance-taxes/water-bills/dispute-a-water-bill/), [stormwater forms](https://water.phila.gov/stormwater/billing/appeals/)
- **M080–M083:** SoCal Water$mart has special marketplace purchase evidence, different pre- and post-project photo requirements and plant exclusions. Philadelphia's annual archive includes a 2025 wholesale excerpt published in 2026. [Device terms](https://socalwatersmart.com/en/commercial/rebates/general-information/terms-conditions/), [turf FAQ](https://socalwatersmart.com/en/commercial/rebates/program-faqs/turf-replacement-program-faqs/), [turf terms](https://socalwatersmart.com/en/commercial/rebates/available-rebates/commercial-turf-replacement-program/turf-replacement-terms-conditions/), [archive](https://water.phila.gov/quality/), [wholesale audience](https://water.phila.gov/drops/2025-drinking-water-quality-report-wholesale-customer-excerpt/)
- **M084–M086:** Lifeline proof requirements vary by basis; phone recertification is available only when documentation is unnecessary. Verizon distinguishes multi-country TravelPass use within one session from the different-fee exception. [USAC proof guide](https://www.lifelinesupport.org/supporting-documents/), [recertification](https://www.lifelinesupport.org/recertify/), [TravelPass](https://www.verizon.com/support/travelpass-faqs/)
- **M088–M089:** T-Mobile points customers to an exact code on their bill or notification. Archived offers R339 and R340 overlapped in October 2025 and advertised the same maximum monthly credit. USAC separately documents the applicant's E-Rate invoicing choice and the provider's billing obligations. [Code lookup](https://www.t-mobile.com/support/new-to-tmobile/promotional-cards-credits-and-rebates), [2025 archive](https://www.t-mobile.com/offers/promotionaloffers-2025), [2026 archive](https://www.t-mobile.com/offers/promotionaloffers-2026), [applicant process](https://www.usac.org/e-rate/applicant-process/invoicing/), [provider process](https://www.usac.org/e-rate/service-providers/step-5-invoicing/)

### Inferences

`Direct` means the cited publisher documents the task or lookup. `Adjacent` covers a proposed comparison of inconsistent publications (M070) and reconstruction when a promotion code is missing (M088). For the latter, require a confirmed code before attributing a specific offer. Prefer the published code lookup whenever the code is available.

### Gaps

No measured frequency for the Oregon discrepancy, missing promotion codes or field connectivity problems was established. Confirm applicable editions and any local exceptions with the owner before a pilot. A reference page alone cannot establish an individual's account status, award, fees due or eligibility.

## 3. How should the 10× hurdle be tested at equal quality?

### Takeaway

Measure time to a human-checked citation or justified escalation. Every `target` is a **test threshold of 10**, with no measured commercial uplift. The local evidence experiment found the same factual correctness in both modes on its transfer set under a permissive reading. [Experimental results](../../research/colbert/experiment/README.md#did-the-answer-improve)

### Cited Findings

- On the small transfer set, both ordinary and filtered generation scored 15/24 under that reading. The test indexes contained at most three chunks. The authors recommend shadow evaluation. [Experiment design and limits](../../research/colbert/experiment/README.md)
- The resolver is separate from ordinary chat. Its guarantee starts with a confirmed key and an approved snapshot; it neither interprets historical dates automatically nor establishes that an import is complete. [Moltar synthesis](../../journal/moltar_synth.md), [typed input rules](../../journal/moltar_resolve.go)

### Inferences

1. Preselect comparable case sets, including routine, ambiguous, missing and superseded evidence. Use authorized, redacted text with source headings and page IDs. Select the relevant corpus manually. `Search` requires human review of the retrieved passages. Only M087 assumes integration of the separate typed prototype.
2. Compare trained staff in randomized order on matched cases against the current workflow and the strongest simple alternative: local exact or full-text search, a keyed table, a saved checklist or the operator's tool. Give both local methods the same approved inputs. Include normal connected conditions and report disconnected cases separately.
3. Start at receipt of the question. Stop at the checked citation set or justified escalation. Include key confirmation, retries, review and fallback time. Count unresolved failures at a common prespecified timeout. Blind reviewers score scope, edition, completeness, incorrect assertions, escalation and answer coverage. A faster arm must at least match the comparator on each quality measure.
4. Divide the fastest qualifying comparator's median seconds by Moltar's median seconds. Require a ratio of at least 10 and report uncertainty. Reject any advantage that depends on excluding failures or withholding the incumbent's index. Record preparation, refresh and review labor separately before any economic claim.

### Gaps

These pilots have not been run. No OCR, image judgment, automatic translation, live account integration, verified free-text output, eligibility decision, regulatory approval or savings estimate is assumed. Environmental report requests stop at document identification. Commercial terms and program materials require owner approval and a refresh process before field use.
