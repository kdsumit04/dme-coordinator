# Medicare facts for K0001 (standard manual wheelchair)

Researched 2026-12-09. These facts are encoded as deterministic rules in the case engine, so every rule
cites one row here (code and docs cite the row ID). **Status** says how sure we are:
`VERIFIED` means read on an official page, `SNIPPET` means seen in a search result from an official
source but not read in full, and `UNVERIFIED` means it is a config value and must not be shown to a
patient as fact.

| ID | Fact | Status | Source |
|---|---|---|---|
| M1 | Medicare pays for DME only if (a) a treating practitioner orders it as medically necessary and (b) the supplier is enrolled in Medicare. | VERIFIED | https://www.medicare.gov/coverage/wheelchairs-scooters |
| M2 | **Participating** suppliers must accept assignment, so the patient owes the Part B deductible plus 20% of the Medicare-approved amount. Non-participating suppliers may refuse assignment, and then the patient may pay more, or even the full rental cost upfront. | VERIFIED | medicare.gov (as M1) |
| M3 | The 2026 Part B deductible is **$283** (it was $257 in 2025). Coinsurance is 20% of the approved amount. | VERIFIED | https://www.cms.gov/newsroom/fact-sheets/2026-medicare-parts-b-premiums-deductibles |
| M4 | K0001 coverage criteria (LCD L33788). Criteria **A–E** are all required, and **F or G** must also be met. A: a mobility limitation impairs MRADLs (toileting, feeding, dressing, grooming, bathing) at home. B: the limitation is not resolved by a cane or walker. C: the home allows the chair (access, space, surfaces). D: the chair will significantly improve MRADLs and will be used regularly at home. E: the patient has not said they are unwilling to use it. F: the patient can safely self-propel. G: a caregiver is available, willing and able. | VERIFIED | https://www.cms.gov/medicare-coverage-database/details/lcd-details.aspx?lcdid=33788 |
| M5 | **KX** modifier only if every criterion is met *and* documented in the medical record. GA applies with a valid ABN, GZ with no ABN, and GY for use outside the home only. A claim line with none of KX/GA/GY/GZ is rejected. | VERIFIED | Policy Article A52497 https://www.cms.gov/medicare-coverage-database/view/article.aspx?articleid=52497 |
| M6 | **Standard Written Order (SWO)** elements: beneficiary name or MBI, order date, general item description (HCPCS code or narrative), quantity, treating practitioner name or NPI, and practitioner signature. A signature stamp is not acceptable. | VERIFIED | 42 CFR 410.38(d)(1); Article A55426 |
| M7 | For K0001 the SWO must reach the supplier **before claim submission**, not before delivery. K0001 is **not** on the Required Face-to-Face / Written-Order-Prior-to-Delivery list. So no face-to-face is mandated and a verbal order may be used to dispense. | VERIFIED (list PDF read; K0001 absent) | https://www.cms.gov/files/document/required-face-face-encounter-written-order-prior-delivery-list.pdf |
| M8 | The medical record must support criteria A–G and must exist on or before the first date of service. Supplier-prepared statements alone are insufficient. | VERIFIED | Article A55426 |
| M9 | The ordering practitioner's NPI and name must match a PECOS record with an eligible specialty (CMS **Order and Referring** file), or the claim is denied. The match is on NPI, then the first letter of the first name plus the first 4 letters of the last name. | SNIPPET (CGS job aid, older) | https://www.cgsmedicare.com/jb/claims/denials/ordrefjobaid.html |
| M10 | K0001 is **capped rental**: 13 continuous months, after which the patient owns it. Modifiers are RR plus KH (month 1), KI (months 2–3), KJ (months 4+). | SNIPPET (exact KJ range unverified) | CGS supplier manual ch.5 |
| M11 | No prior authorization is known for K0001. The PMD codes K0800–K0864 are on the PA list. | UNVERIFIED (very likely) | Required PA list, not opened |
| M12 | **Proof of delivery** requires beneficiary or designee signature, the date, delivery address, item description, and quantity. The signed date becomes the date of service. Retain 7 years. | VERIFIED | Article A55426 |
| M13 | Manual wheelchairs had an improper payment rate of **22.1%** (2025 reporting period). **68.8%** of those errors were insufficient documentation. | VERIFIED | https://www.cms.gov/training-education/medicare-learning-networkr-mln/compliance/medicare-provider-compliance-tips/manual-wheelchairs |
| M14 | Illinois is in DME MAC **Jurisdiction B** (CGS Administrators). | VERIFIED | CMS MAC Jurisdiction B page |
| M15 | The Illinois K0001 monthly rental fee-schedule amount was **not found**. It is a config value marked `verified: false`, so it is never quoted to a patient as a dollar figure (D19). | UNVERIFIED | CMS DMEPOS fee schedule files (zip/xlsx) |
| M16 | K0001 definition: weight over 36 lb, seat height of 19 in or more, weight capacity of 250 lb or less. | VERIFIED | Article A52497 |

## What this means for the system

- **The order is the long pole, not delivery.** Because K0001 is not WOPD-listed (M7), a supplier *may*
  deliver on the verbal order. We still require a valid SWO before we schedule delivery (D16). The
  supplier cannot bill without one, and "delivered but unbillable" is exactly how cases restart and
  patients end up with a bill.
- **Most denials are documentation denials (M13), and most of those are catchable before the claim.**
  We validate the SWO elements (M6), the HCPCS match, PECOS eligibility (M9), and a criteria A–G
  documentation checklist (M4, M8) when the order arrives, not after a denial.
- **The cost line we tell Eleanor uses only VERIFIED facts:** 20% coinsurance after the Part B deductible
  (M3), with the deductible taken from the per-year map. That holds only if the supplier is *participating*
  or accepts assignment (M2), which is a hard supplier requirement. The 13-month capped-rental fact (M10)
  is SNIPPET-grade and is never said to the patient.
