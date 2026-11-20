# Connect Devin to the private transfer repository

Use `smartlotus/doastra-devin` on `main`. It was selected as the small transfer repository with fresh Git history. `smartlotus/doastraforgpt` is the historical source. Find exact source refs and archived evidence through [SOURCE_MAP.md](SOURCE_MAP.md) and [the evidence index](evidence/README.md). The four Devin VMs need only the transfer repository and the files used by their assigned work.

## One-time setup by the account owner

1. In Devin, open **Settings → Connections → GitHub → Connect**. In GitHub choose **Select repositories** and grant access to `smartlotus/doastra-devin`. On Enterprise, the admin may also need to assign the repository to the Devin organization in **Settings → Repositories**. Check that the repository appears in the session composer. Protect `main` and reserve merges for the project coordinator with the branch protections available in your account. [Devin GitHub integration](https://docs.devin.ai/integrations/gh)
2. Use **Settings → Environment → Blueprints** and add the transfer repository at repository scope. Use the checked-in [Linux blueprint](../.devin/blueprint.yaml), or paste it into that repository's Blueprint editor. Review the build steps before saving. The repo blueprint selects `main` with depth 1 and skips tags, submodules and LFS. A stock Blueprint uses full history by default. Repo `clone.ref` accepts a branch or tag, so verify the exact commit in the first session. If your organization only offers classic Machine/Repo Setup, add the isolated transfer repo there and use `python3 scripts/devin/check_bundle.py` for the test command. Its default checkout strategy is account-controlled. [Environment setup](https://docs.devin.ai/onboard-devin/environment) · [Blueprint clone fields](https://docs.devin.ai/onboard-devin/environment/blueprint-reference#clone)
3. Wait for a successful Linux environment build, then start one pilot session and paste the R0 prompt in [FIRST_MESSAGES.md](FIRST_MESSAGES.md). Ask R0 to report the commit, visible base dependencies, free disk and smoke result. After the pilot passes, open each of the other three prompts in its own session, with the same reviewed base SHA. Keep four named sessions and separate topic branches. If the organization queues or limits them, let admitted work finish before starting the rest. Each new Linux session boots its own copy of the snapshot. Save code checkpoints to Git and evidence through the existing provider, so the work survives starting a new session. [How Devin sessions start](https://docs.devin.ai/onboard-devin/environment#how-sessions-work)
4. Keep the [optional periodic wake-up](SCHEDULE.md) disabled until the pilot and branch workflow pass. The project receipts give you the current exact archive identities. Request read access only for the provider object involved in an assigned task.

The repository places skills under `.agents/skills/`. Connected cloud Devin repositories support automatic discovery, and Devin automatically includes the first 16 KiB of each `AGENTS.md`. The first messages also require a direct read of the files, which works in manual or archive checkouts. Verify the selected revision before invoking a skill. [Cloud skill discovery](https://docs.devin.ai/product-guides/skills#skill-discovery) · [AGENTS.md support](https://docs.devin.ai/onboard-devin/agents-md)

## Verify the first checkout

Set `DOASTRA_TRANSFER_SHA` to the commit in the verified handoff delivery. A later approved base can be used after R0 records it with its branch and SHA. In the transfer repository's Bash terminal run:

```bash
set -eu
: "${DOASTRA_TRANSFER_SHA:?set the reviewed 40-hex transfer commit}"
test "$(git rev-parse HEAD)" = "$DOASTRA_TRANSFER_SHA"
git rev-parse --is-shallow-repository
git config --get-all remote.origin.fetch
git count-objects -vH
du -sh -- .git .
df -h -- .
python3 --version
python3 scripts/devin/check_bundle.py
```

The common check uses the Python 3.11+ standard library. The Blueprint selects Python 3.11. A manual setup should use an available supported Python 3.11+ and use it consistently for the documented `python3` commands. Install task-specific Linux dependencies on demand with the scoped commands in [SOURCE_MAP.md](SOURCE_MAP.md). Keep shared snapshots small. Heavy training environments, model weights, datasets, complete runtime directories, Windows host caches and original archives belong on their existing provider. Use disabled pip caching for small task dependencies and check peak temporary space before installing a new package. A branch returning a different SHA or a failed smoke check blocks the affected setup until R0 reconciles it.

## Manual low-disk checkout

Use this in an empty approved workspace when the Blueprint is unavailable or a prior default setup fetched too much. Use the integration's authenticated Git transport. A human may configure `gh auth setup-git` with an already approved GitHub CLI identity if the integration credential is unavailable in that shell. Check the destination's parent with `df -h .` before cloning. The partial clone initially omits history beyond depth 1 and can lazily retrieve blobs the checkout needs.

```bash
set -eu
: "${DOASTRA_TRANSFER_SHA:?set the reviewed 40-hex transfer commit}"
export GIT_LFS_SKIP_SMUDGE=1
git clone --branch main --single-branch --depth 1 --filter=blob:none --no-tags \
  https://github.com/smartlotus/doastra-devin.git doastra-devin
cd doastra-devin
test "$(git rev-parse HEAD)" = "$DOASTRA_TRANSFER_SHA"
git rev-parse --is-shallow-repository
git config --get remote.origin.promisor
git config --get-all remote.origin.fetch
du -sh -- .git .
python3 scripts/devin/check_bundle.py
```

Git should report a shallow repository and `true` for `remote.origin.promisor` on this manual path. Blueprint clones need the shallow check but do not promise a promisor remote. Avoid deepening or fetching all refs to satisfy an unrelated history lookup. For one old source item, read the pinned file through authenticated GitHub API access if granted. If the exact committed tree is oversized regardless of history, update the reviewed lightweight transfer tree or use a narrow pinned-path read; shallow cloning still needs blobs for the files checked out.

For read-only inspection without a Git object store, GitHub also provides an authenticated source archive pinned to the full commit. Use an authenticated `gh` shell with **Contents: read**. The verified archive should come from the transfer repository and an operator-reviewed SHA. Use a fresh destination. The archive creates a plain source tree suitable for the bundle and evidence verification commands. Use Git for a branch that needs to write changes.

```bash
set -eu -o pipefail
: "${DOASTRA_TRANSFER_SHA:?set the reviewed 40-hex transfer commit}"
[[ "$DOASTRA_TRANSFER_SHA" =~ ^[0-9a-f]{40}$ ]]
test "$(gh api "repos/smartlotus/doastra-devin/commits/$DOASTRA_TRANSFER_SHA" --jq .sha)" = "$DOASTRA_TRANSFER_SHA"
mkdir doastra-devin-source
gh api "repos/smartlotus/doastra-devin/tarball/$DOASTRA_TRANSFER_SHA" \
  | tar -xzf - -C doastra-devin-source --strip-components=1
cd doastra-devin-source
python3 scripts/devin/check_bundle.py
```

See [GitHub's source archive endpoint](https://docs.github.com/en/rest/repos/contents#download-a-repository-archive-tar). The stream avoids saving a second compressed copy on the VM.

## Provider access

Follow [CLOUD.md](CLOUD.md) for the project's existing provider and Drive workflow.

| Use | Grant | Where it belongs |
|---|---|---|
| Read and checkpoint transfer code | Devin GitHub App access to `smartlotus/doastra-devin` and the necessary topic-branch permissions | Settings connections and GitHub repository rules |
| Check historic source or evidence | Coordinator-provided exact file/ref, or independently approved read-only access to the original repository or private object | GitHub/Drive/Kaggle's existing authorization. Share only the named files or provider objects needed. |
| Read an already assigned cloud job | Existing approved provider identity and exact job alias/id/version resolved against the original owner | The operator's authorized provider session or a scoped read-only credential where the provider supports one |
| Provider compute, publication or release | Explicit named run delegation and provider authorization | Original Colab/Kaggle/Drive control paths. Keep the original project's storage destination and budget. |
| Optional schedule preflight | Dedicated fine-grained GitHub credential with **Contents: read** to the transfer repo only | Attach in the automation's script secrets under `DOASTRA_GITHUB_READ_TOKEN`. The common snapshot needs no token. |

Configure sensitive values in the provider's secret store or the scoped Devin Secrets UI. Ambient blueprint secrets can be available across builds and sessions. Keep general snapshots free of Google OAuth refresh material, Kaggle execution tokens, private browser cookies and original host credentials. A Google account login or Drive consent can require its owner. Use approved sign-in and review scopes in the provider UI, then let assignees consume authorized metadata or compact receipts. [Devin Secrets](https://docs.devin.ai/product-guides/secrets)
