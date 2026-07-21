# Sources Register

## Source policy

This register separates curriculum authority, technical references, and visual licensing. A source appearing here is not automatically endorsed: its claim relevance, version, license, and accessibility must be checked before use.

For future work:

- prefer original papers, official documentation, standards, model cards, and primary engineering reports;
- use secondary tutorials for intuition only when the underlying technical claim is independently supported;
- record source title, author/organization, URL, access date, module, claims supported, and visual license where applicable;
- cite a claim near the relevant prose as well as registering reusable sources here;
- do not infer proprietary model details from unsourced diagrams or social posts;
- create original visuals when a usable license or faithful attribution cannot be established.

## Authoritative curriculum input

| Source | Role | Accessed | Notes |
|---|---|---|---|
| `C:\Users\Admin\AppData\Local\Temp\codex-clipboard-954b051e-f138-4dac-8673-443f6db5ae46.png` | User-supplied syllabus image | 2026-07-21 | Authoritative for topic order, 20 numbered teaching items, four projects, and listed resources. The image itself does not label calendar weeks. |
| `C:\Users\Admin\.codex\attachments\0351f60e-4d59-4ad7-9e5f-b3fdd9e532f0\pasted-text.txt` | User-supplied execution specification | 2026-07-21 | Authoritative for safety constraints, audit/control-file requirements, workflow phases, and approval checkpoint. |

Local attachment paths are control evidence, not portable learner-facing links.

## Resources named in the syllabus image

These were transcribed from the image. They have **not yet been evaluated or assigned to modules** during Phase 1.

| Title | URL | Source type | Potential module | Why it may be used | Accessed / status |
|---|---|---|---|---|---|
| Coursera (free) | Not specified | Course platform | Unassigned | Possible structured supplementary learning | 2026-07-21; exact course and access terms needed |
| Cognition blog | <https://cognition.ai/blog/1> | Company engineering/product blog | Project 03 | Possible primary product context for a scoped Devin-style coding-agent project | 2026-07-21; user-specified, not yet evaluated |
| Anthropic Engineering | <https://www.anthropic.com/engineering> | Company engineering blog | 07, 09–14, 18 | Possible primary engineering reports on agents, context, tooling, and evaluation | 2026-07-21; user-specified, evaluate article by article |
| Andrej Karpathy YouTube channel | Not specified | Educational videos | 00, 01, 04, 05 | Possible intuition and implementation support | 2026-07-21; canonical channel/video URLs needed |
| 3Blue1Brown | Not specified | Educational visual explanations | 01, 04 | Possible mathematical intuition and visual references | 2026-07-21; canonical topic/video URLs needed |
| LangChain blog | <https://blog.langchain.com/> | Framework/company engineering blog | 07, 09–12, 18 | Possible framework, memory, agent, observability, and evaluation context | 2026-07-21; user-specified, evaluate claim by claim |

## Existing repository-source audit

- 76 real external URLs were extracted from the current Markdown and notebooks, plus one intentional `example.com` tokenizer-demo URL that is not a citation.
- A basic reachability check returned HTTP 200 for 55 URLs.
- One DataInterview page returned HTTP 429, which indicates rate limiting rather than a confirmed dead link.
- Twenty arXiv checks failed because the local environment could not verify the TLS certificate; those links are **unverified**, not classified as broken.
- The raw Tiny Shakespeare data URL used by the training notebook was reachable, but the notebook does not yet pin or checksum the input.
- No broad gap-filling web research was performed in Phase 1. Existing URLs will be deduplicated, evaluated, and assigned claim-by-claim during the relevant module.

## Existing visual-source audit

| Visual | Current source state | Decision gate |
|---|---|---|
| Six root PNG files | No creator, source URL, license, or embedded repository metadata found | Recreate as original diagrams or establish permission before canonical use. |
| Transformer architecture visual in end-to-end notes | Attribution/license appears present | Re-verify source page and license before release. |
| Backpropagation SVG in tensor notes | CC BY 4.0 attribution appears adequate | Verify exact creator/source and retain attribution. |
| Small-model workflow visual | Commons-based source appears present but creator/editor attribution is incomplete | Complete attribution or recreate. |
| Modern attention-head visual | Source exists but author credit needs strengthening | Complete attribution or recreate. |

## Module research register

This table is intentionally empty of invented sources. Populate it during module work after direct verification.

| Module | Primary sources selected | Official docs selected | Secondary intuition | Visual/license record | Review status |
|---|---|---|---|---|---|
| 00–20 and Projects 01–04 | Pending | Pending | Pending | Pending | Not started |
