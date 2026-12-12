# Novo Nordisk repository governance

## Branch ownership

- Main is the shared project baseline: common infrastructure,
  dataset and evaluation contracts, shared deployment, and
  explicitly accepted team-level deliverables.
- All personal or non-team-shared development belongs on that
  contributor's own long-lived logical workstream branch.
- The repository owner follows the same rule as other contributors.
- Continue an existing workstream on its existing branch.
- Branches represent independent development lines, not individual
  tasks, bug fixes, documents, experiment versions or agent sessions.
- Do not create additional permanent branches without an explicit
  owner instruction.
- Temporary branches are permitted for necessary isolation and PR
  review. Once integrated, verify preservation and delete them.
- Never leave a task branch behind merely as a version record.
- Use commits, run directories, configuration hashes, immutable
  tags and experiment reports instead.
- Never modify, merge, rename, rebase or delete teammate-owned
  branches without their explicit permission.
- Preserve summer-archive unchanged.

## Promotion and synchronization

Do not automatically merge entire personal workstreams into main.
Promote only explicitly accepted shared changes or milestone results.

Synchronize reviewed shared changes into workstreams selectively.
Inspect any merge that contains worktree deletions; never allow
main cleanup commits to erase workstream-specific implementation.

Before deleting a file or branch, verify that its complete work
and required source history remain accessible elsewhere in the repo.

Do not force-push or rewrite published history.

## Data and research

Use the frozen patient split and canonical dataset.
Preserve original labels and physical image geometry.

Keep medical images, patient-level outputs, credentials and large
checkpoints in authorized private storage. GitHub contains code,
schemas, aggregate results and provenance.

Record immutable code, data, configuration and artifact identities.

## Execution and security

Use explicitly approved workstream sources for credential-bearing jobs.
Never grant arbitrary branch code access to shared secrets.
Do not bypass environment restrictions or identity checks.

Do not start GPU training or paid resources without explicit authorization.

For authorized GPU runs, observe approximately the first ten minutes
of actual computation, report measured health, then leave healthy
training unattended. Preserve automatic checkpointing and independent
result recovery.

Do not create redundant benchmarks or new infrastructure projects
when narrowly scoped changes suffice.

Repository organization work does not authorize model training.

### Logical workstreams and branch lifecycle

- The owner's canonical model branches are `model/unet25d-kaggle` and `model/longitudinal-tracking`. Each represents one enduring workstream.
- Model versions belong in commits, experiment directories, configuration manifests, immutable references and reports.
- Temporary branches serve a specific review, protection or integration need. Verify preservation and execution dependencies, close superseded PRs, and remove unnecessary temporary branches before final handoff.
- Verify the actual remote branch inventory before closing a maintenance task. Prefer fast-forward integration. Preserve exact-source authorization, teammate ownership and the frozen summer archive.

### Authorized compute and unattended execution

- Repository maintenance grants no new training or compute authority.
- For explicitly authorized GPU work, select settings using measured throughput, utilization, memory and I/O. Reuse safe preprocessing, transfers and model initialization.
- Run essential startup checks within the authorized run. Observe approximately ten minutes of actual healthy computation and then leave cloud execution unattended.
- Retain immutable committed results. Recover unfinished units within the approved experiment, exact source, resources and compute budget.
- Stop on completion, a genuine technical blocker or a budget limit. Use existing scoped authorization and avoid redundant benchmarks or infrastructure.

### Longitudinal Kaggle execution ownership

- For authorized longitudinal Kaggle experiments, the agent owns routine operations end to end. Read provider and R2 logs, diagnose failures, verify data and releases, repair and test code, recover immutable results, and resume eligible unfinished units within the approved source, data, spending and cumulative GPU boundaries.
- Use the authorized Kaggle Batch path first. If a prolonged queue prevents execution, verify the original job is terminal and resources are released, then publish the checked Interactive fallback without running it. Request only the owner's single Run All action, with the precise private notebook link and current authorization window. Resume autonomous diagnosis, monitoring and recovery immediately afterward.
- Use authorized API, CLI, execution and private receipt channels for routine checks. Preserve the exact run identity and report inaccessible diagnostics with the supporting provider response. Keep workstream changes on the existing longitudinal branch.
- Continue from intermediate milestones while authorized and operationally feasible. Report actual experiment completion, a verified technical blocker, or exhaustion of the approved budget. Compute availability and owner authorization are independent requirements.

### MetSeg branch governance

- Maintain MetSeg research, Kaggle publication, diagnostics and recovery on `model/longitudinal-tracking`. Initiate a shared-main promotion PR only upon an explicit owner request for that shared deliverable.
- Check workflow ref restrictions and actual environment branch policies before dispatch. Use a permitted branch route, an existing authorized independent environment or direct authenticated Kaggle publication. Preserve shared credential boundaries, teammate branches and the common submission lock and cumulative budget across routes.
