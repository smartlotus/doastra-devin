# Persistent Drive transport and isolated cloud runtimes

New human direction,2026-10-21: source chat01a15d04-fa0b-77f2-96f1-9310ae8e1785, human message01a15d05-53ca-7852-a850-02a76a458929 and coordination approval01a15d07-17bd-72c2-b6ff-433114eaa8b2. Prepare a reusable local CLI login, automatic token refresh and per-line named Colab runtimes. This revision changes future transport and scheduling only; all active/frozen scientific contracts, prior expenses, failures and UNKNOWN remain intact.

## Owners and limits

- Public chat01a158e1 owns shared CLI source, transport validation and resource accounting. Source chat01a15d04 owns first Google Cloud console/client setup and human interaction. No duplicate client creation, credential mutation or runtime controllers.
- Existing new-day20CU/no-purchase total remains, including all current costs and closeout reserve. Per-line slices and actual provider limits still apply. Parallelism is a capability to use when tasks are ready, not a requirement to rent one idle machine per line.
- Every future line has its own namespace, exact alias/endpoint, account fingerprint, source/run and owner. Mainline/B1/B2/Can/Smol do not control each other's machines. B2's existing shared-CPU contract is unchanged; a new independent runtime needs its own bounded scope.
- The same run has one writer. Heavy GPU/render conflicts on the same physical runtime remain serial. Independent, qualified cloud VMs may compute/render concurrently under the user's new direction, actual account quota and total20CU. Do not apply the old local-machine rendering lock across independent VMs. Existing B1 single-render ticket is historical and not edited by this revision.

## Separate compute identity from storage identity

Colab CLI login controls runtime allocation and transfer. A Google Drive mount on each new VM uses a separate ephemeral credential-propagation flow. A successful Colab login does not prove that flow succeeds.

Use a self-owned Desktop OAuth client with Drive API enabled. Request only drive.readonly for existing inputs and drive.file for objects created by this application. Store refresh credentials only in the project private local directory; never put them in a source bundle, checkpoint, public receipt or VM environment package. New VM clients receive short-lived access credentials through private files, not command-line arguments. Those tokens are not Google-enforced per-folder credentials; namespace isolation is checked by this client, not claimed as a security boundary.

External Testing apps with Drive scopes can have seven-day refresh tokens. CLI records declared consent mode and displays this limitation; it cannot verify console publication or promise permanent access. Revocation/expiry remains a genuine provider input. Console setup and first actual consent are not simulated.

## Execution and acceptance

Local CLI -> Drive API immutable resumable object -> provider byte/hash readback -> committed receipt. The VM uses its temporary disk for work; Drive holds environment/input/full checkpoints. Do not replace Drive with an unverified local directory named `/content/drive`.

Before new paid work: actual local login+refresh, bounded small upload/provider readback and old-input access. Before claiming cloud migration: independently restore a source/environment object on a new bounded VM and verify it. Complete training recovery is a separate gate. No historical mount receipt or synthetic fixture substitutes for these checks.

On an ambiguous upload, preserve its stable file ID and private session journal. Reconcile that session; do not create another generation automatically. Save every committed generation and apply existing backpressure/closeout limits. No remote cloud self-release guarantee is added: current owner controllers still depend on local Windows/WSL/network.

B1's first CPU attempt is closed after487.659367seconds,0sourceupload/environment/native/root/training. Its first finalPOST400 and second interrupted request are distinct outcomes. The second trace GET200/dryrunPOST200 did not reach finalPOST or new user consent. Do not replay its scientific roots or refund its allocation. All133 candidate roots remain NOT_RUN.
