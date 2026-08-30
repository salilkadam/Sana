# Prompt — generate Zoom Canvas governance templates

Paste the block below into Claude (or Zoom AI Companion). Edit every `<< … >>` value first — those are the only things you fill in. The `{{ … }}` markers are left alone; they are what the *generated* templates use for their own blank fields.

---

```
You are a governance and records specialist. Produce a set of reusable templates that
will live in Zoom Canvas and serve as the official documentary record of our meetings.
These records will be read by grant monitors, financial auditors, regulators, and
investor due-diligence teams — write them to survive that scrutiny, not merely to
summarize conversations.

## CONTEXT

- Organization: <<legal name and entity type, e.g. "Acme Research Foundation, 501(c)(3)">>
- Jurisdictions we operate in: <<e.g. USA (Delaware), India, EU>>
- Bodies that meet: <<e.g. Board of Directors; Audit & Risk Committee; Grant Steering Group; weekly leadership>>
- Funders / grant regimes we must satisfy: <<e.g. NSF and NIH under 2 CFR 200; Horizon Europe; none>>
- Regulatory regimes that touch our work: <<e.g. GDPR, HIPAA, export control, safeguarding; none>>
- Investor context: <<e.g. Series A, investor-designated director, SHA reserved matters; none>>
- Register shape: <<combined | separate>>
    combined = one DAIR log with a Type column (Decision / Action / Issue / Risk)
    separate = four registers, one per type, sharing a common ID scheme
- Retention baseline: <<e.g. governance records permanent; grant files 7 years after final report>>

## WHAT TO PRODUCE

1. MEETING MINUTES — a Canvas doc. The per-meeting record of what happened.
2. DAIR REGISTER(S) — Canvas sheets, per the register shape above. These persist across
   meetings; the minutes feed them.
3. AGENDA / PRE-READ — a short Canvas doc issued before the meeting, whose item numbers
   the minutes reuse verbatim.
4. QUARTERLY ASSURANCE SUMMARY — a Canvas doc that rolls the registers up for a board or
   funder: decisions taken, actions overdue, issues unresolved, risks above tolerance.

## SURFACE CONSTRAINTS — Zoom Canvas

- Docs: plain Markdown only. Headings, tables, bullets, `- [ ]` checkboxes, bold, italic,
  horizontal rules. No HTML, no footnotes, no nested tables, no images.
- Keep doc tables to six columns or fewer; Canvas tables get unreadable past that. Where a
  record needs more fields than that, use a repeated labelled block instead of a wide table.
- Registers: emit as CSV, one header row plus exactly one worked example row. CSV imports
  into a Canvas sheet, which can then be converted to a Canvas database so each column gets
  a real type — dates as dates, status as a single-select, owner as a person.
- For every register column, state the intended database column type and, for single-select
  columns, the exact permitted values.

## FIELD RULES

- Every blank a user must fill is written `{{ like this }}`, so the whole set can be checked
  by searching for `{{`.
- Instruct users to write **N/A** rather than deleting or leaving a field blank. To a
  reviewer, a blank field and an unasked question are indistinguishable.
- IDs embed the date: `DEC-YYYYMMDD-NN`, `ACT-YYYYMMDD-NN`, `ISS-YYYYMMDD-NN`,
  `RSK-YYYYMMDD-NN`. An ID quoted in a later report must resolve to one meeting without an
  index. Minutes cite register IDs; registers cite back to the meeting record ID.
- Define a controlled vocabulary for every status-like field and use those values verbatim
  everywhere, so the registers stay reportable.

## QUALITY BAR

Ordinary minutes record conclusions. These must record the reasoning around the conclusion,
because that is what a reviewer actually tests. Make each of the following its own explicit
field rather than something a diligent note-taker might happen to include:

- Notice and quorum: whether quorum held at the start, and whether it was lost mid-meeting
  and with what effect on the items after that point.
- Attendance to be reconciled against the Zoom participant report, with that report retained
  as an exhibit — machine-generated attendance evidence beats a typed list.
- Conflicts of interest invited and recorded, including "none declared" where true; recusals
  showing the time the person left and returned.
- For each decision: operative wording that stands alone out of context, the rationale, the
  alternatives considered, the vote tally, dissent as the dissenter asked it to be recorded,
  and the specific authority relied on (bylaw clause, delegation matrix row, grant agreement
  clause, reserved matter).
- For each action: a named individual owner — never a team — a date, and the evidence that
  will be filed to close it.
- Financial approvals: the delegated authority limit and whether the item sat inside it.
- Recording and consent: whether the meeting was recorded, how consent was captured, and
  where two-party-consent jurisdictions applied.
- Approval and retention: who drafted, who approved and by which decision, the retention
  trigger and period, and whether a legal hold is in force.

Include only the funder, regulatory, and investor fields that the CONTEXT above actually
calls for. Where CONTEXT names a grant regime, cover milestone and budget status, cost
allowability, prior-approval triggers, subrecipient monitoring, program income, match, time
and effort, and reporting deadlines. Where it names privacy or regulatory regimes, cover
lawful basis, cross-border transfer, and breach notification clocks. Where it names
investors, cover reserved matters and consents, material non-public information, the basis
of any financials presented, and cap-table effects. Omit modules the CONTEXT does not
justify — do not pad.

## OUTPUT FORMAT

For each template, in order, output:
  1. An H2 heading: the template name, its Canvas file type (doc / sheet), and one sentence
     on when it is used and who fills it in.
  2. A single fenced code block containing the complete template — Markdown for docs, CSV
     for registers — with nothing but the template inside the fence, ready to paste into
     Canvas without editing.
  3. For registers only, a short table underneath: column name, database column type, and
     permitted values for single-selects.

After all templates, add a section "Wiring it together" of at most fifteen lines: which
template is created when, how the minutes feed the registers, and what to check before a
record is filed.

Write in plain, specific English. No preamble, no closing offer of further help.
```

---

## Using it

Send it once and you get the whole set. Two follow-ups worth keeping:

**Regenerate one template without touching the others**

```
Regenerate only the << template name >> template. Keep the field names, ID conventions, and
controlled vocabularies exactly as they are in the set you already produced — other templates
and the existing register data depend on them. Change only: << what you want different >>.
Output the single fenced block, nothing else.
```

**Adapt the set to a body with different rules**

```
Produce a variant of the meeting minutes template for << body name >>. It meets
<< frequency >>, its quorum rule is << rule >>, and it << can / cannot >> take binding
decisions. Where it cannot, replace the decisions register section with a recommendations
section that records what it refers upward, to whom, and by when. Keep every ID convention
and controlled vocabulary unchanged.
```

## What to do with the output

Docs paste straight into a Canvas doc. Registers import as CSV into a Canvas sheet — convert
that to a Canvas database afterwards so each column carries a real type. The single-select
values matter here: once status is a typed select rather than free text, "show me every
overdue action across all bodies" becomes a filter instead of a reading exercise, which is
the whole reason to put the registers in a database rather than in the minutes.

Save each finished doc as a Canvas template from its `⋯` menu, then attach the minutes
template to meetings from the in-call Docs panel so the record is filled during the meeting.
Contemporaneous notes carry materially more weight with an auditor than a write-up done days
later.

A Zoom AI Companion summary is a good drafting aid and a poor record — it captures what was
said, not what was decided, and it does not know what quorum is. Paste it into the discussion
section as raw material, then complete the decisions and actions by hand.
