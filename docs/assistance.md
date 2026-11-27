# Assistance record

OpenAI Codex supported literature discovery, experimental-design suggestions,
substantive proposal drafting and editing, requirement checks, and initial
repository organization. Publication details were checked against publisher and
proceedings pages. Implementation descriptions were checked against the pinned
Anomalib source. Dataset access and inventory/integrity checks were recorded in
the local course workspace.

This repository begins with planning documents and setup conventions, without
training or evaluation results. The team is responsible for reviewing and revising
the investigation and substantive writing, implementing and verifying code,
running experiments, interpreting results and understanding the submitted work.
Update this record as the work develops.

Claude Code (Anthropic) generated the initial pipeline code in `src/lightad/`,
`scripts/`, `notebooks/` and `tests/`, plus `docs/code_guide.md`,
`docs/protocol.md` and `docs/dataset_card.md`. The work was based on the
proposal, `configs/study.json` and the local Rice data. Before any
experiment ran, the code was checked with CPU unit tests on synthetic data and
the Rice file listing. The team must review the code, confirm the pilot behaves
as intended and document any changes.
