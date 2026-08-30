# Zoom meeting record template

A governance-grade meeting record designed to be imported into Zoom Docs and reused as a template. It captures the details that grant monitors, auditors, regulators, and investor diligence teams ask for — and that ordinary meeting notes almost never contain: quorum, conflicts declared, alternatives considered, dissent, the authority a decision was taken under, and the retention and approval trail.

## Files

| File | What it is |
| --- | --- |
| `zoom-meeting-record-template.md` | The template. Import into Zoom Docs and save as a reusable doc template. |
| `decision-register.csv` | Cross-meeting decision log. Import as a Zoom spreadsheet. |
| `action-register.csv` | Cross-meeting action log. Import as a Zoom spreadsheet. |

The registers are optional but worth keeping. The per-meeting record is the evidence; the registers are how you answer "show me every decision on this grant" without reopening twelve documents.

## Importing into Zoom

**Zoom Docs (the template itself).** Create a new doc in Zoom Docs and paste the contents of `zoom-meeting-record-template.md` — Zoom Docs converts Markdown headings, tables, and checkboxes on paste. Then open the doc's overflow (`⋯`) menu and save it as a template so it appears when you create a new doc. Menu labels vary slightly between Zoom Workplace versions.

Once saved as a template, attach a copy to each meeting from the meeting's in-call Docs panel, so the record is created and filled in the meeting rather than reconstructed afterwards. Contemporaneous notes carry far more weight in an audit than notes written up days later.

**Zoom spreadsheets (the registers).** Create a new spreadsheet in Zoom Docs and import the CSV. Each register ships with one example row showing the intended level of detail — delete it before use.

**Word or Google Docs instead.** The Markdown converts cleanly via `pandoc zoom-meeting-record-template.md -o meeting-record.docx` if your governance stack lives outside Zoom.

## Using it

Fields to complete are written as `{{ like this }}`. Search for `{{` before filing; nothing should remain. Where a field does not apply, write **N/A** rather than deleting it — a blank field and an unasked question look identical to a reviewer.

Parts 12–14 are modules. Keep what applies to the meeting and delete the rest:

- **Part 12 — Grant and funder compliance.** Award identification, milestone and budget status, cost allowability, prior-approval triggers, subrecipient monitoring, program income, match, time and effort, reporting deadlines, audit findings. Written against Uniform Guidance (2 CFR 200) concepts, which most non-US funders' conditions map onto closely enough to reuse.
- **Part 13 — Regulatory, privacy and policy compliance.** Personal and special-category data, lawful basis, DPIAs, cross-border transfer, breach clocks, export control and sanctions, safeguarding, AI and model governance, policies adopted.
- **Part 14 — Investor, board and VC governance.** Reserved matters and consents, material non-public information, financials presented and their basis, cap table and option grants, related-party transactions, information rights.

Appendix A is a pre-filing checklist. Appendix B fixes the vocabulary — use those values verbatim so records stay searchable and reportable across meetings.

## AI Companion summaries

Zoom's AI Companion summary is a useful drafting aid and a poor record. It captures what was said, not what was decided, and it does not know what quorum is or which authority a resolution was taken under. Paste it into Part 7 as raw material if you like, then complete Parts 8 and 9 by hand. Part 16 records that the summary was used as an aid and that the approved document, not the summary, is the record of the meeting. Keeping that distinction explicit matters if the record is ever challenged.

## Record IDs

Decisions, actions, and risks use `DEC-YYYYMMDD-NN`, `ACT-YYYYMMDD-NN`, and `RSK-YYYYMMDD-NN`. Because the date is embedded, an ID cited in a later meeting, a grant report, or a diligence response resolves to exactly one meeting without needing an index.
