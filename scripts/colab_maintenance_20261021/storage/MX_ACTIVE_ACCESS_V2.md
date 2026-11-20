# MX namespace-path and DIRECT successor

Use `mx01_access_v2.py` with the unchanged function/registration/boundary ABI from
`MX_ACTIVE_ACCESS_V1.md`. READY remains `MX01_ACCESS_V1_READY`.

The namespace source is explicitly fixed to:

`webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/qualification/model_namespaces_v2/namespace-mx01.json`

Its exact SHA remains
`3de1de9909cca643edeca465fa02e1981ee270b43da488d0cbac7ec50fec9c53`, with unchanged
MX parent `1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI`. There is no directory search or
fallback to an unverified source. Missing/wrong namespace bytes reject validation
before grant access. The old v1 file and its historical failed-path evidence stay
unchanged; the MX owner updates only its own candidate registration/source closure
to the new producer SHA.

The pinned session-only `windows_tls_route_v1.py` has SHA
`02fc8489f6ec540deef4f9974d144593eacd8c6c4114fa95aab0b176c6aa23d3` and must be
included in the new host closure. The exporter additionally accepts `route_mode`,
with `DIRECT`, `EXISTING_LOOPBACK_PROXY` or the compatibility default `AUTO_EXISTING`.
Freeze the same explicit mode as the original host controller. There is no
cross-route retry or system proxy/TUN/environment change. TLS verification remains
enabled; connect/handshake is10 seconds and read20 seconds. The exact restored
canonical Drive reader SHA is checked before credential reads.

Registration and UNBOUND behavior remain: `validate_registration(...,
require_bound=False)` can prepare the real current interface without reading grants;
the actual exporter requires complete bound data/model/execution hashes and the
closed unit/pending-write declaration. This validates caller declarations, not
scientific admissibility or execution authority. The current formal inputs remain
UNBOUND. No real refresh or MX VM was executed by this interface revision.

Seventeen local fake-grant/HTTP/Windows-lock cases passed, including missing current
namespace refusal, UNBOUND refusal and the exact production session factory's
explicit DIRECT/TLS10 properties. The unchanged credential target, grant/scopes,
exclusive master lock, one-POST/event rules, actual expiry, qualification-force
restriction, worker promotion/probe/CONFIRM and host guard responsibilities retain
the v1 contract. No scientific or cloud qualification follows from these tests.
