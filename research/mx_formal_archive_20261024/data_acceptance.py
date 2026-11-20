"""Consume the original DATA192 fresh-CPU acceptance without rewriting it."""
def validate(publication, publication_sha256, provider, admission, manifest_sha256):
    reference=provider['post_release_readback_receipt']
    final=publication.get('final',{})
    proof=final.get('full_readback',{})
    expected={k:provider[k] for k in ('transport_schema','artifact','descriptor','parts')}
    if (reference['sha256']!=publication_sha256
            or publication.get('status')!='DATA192_FRESH_CPU_INDEPENDENT_READBACK_VERIFIED_RELEASED'
            or final.get('status')!='DATA192_FRESH_CPU_FULL_READBACK_AND_METADATA_PASS'
            or final.get('artifact')!=expected or final.get('admission')!=admission
            or final.get('independent_CPU') is not True
            or publication.get('source_release',{}).get('status')!='RELEASE_CONFIRMED'
            or publication.get('verifier_release',{}).get('status')!='RELEASE_CONFIRMED'
            or publication.get('release')!=publication.get('verifier_release')):
        raise ValueError('Original fresh CPU publication/readback/release evidence differs')
    if (proof.get('status')!='SAVED_TAR_ALL_PARTS_FULL_SHA_AND_METADATA_RECOVERED'
            or any(proof.get(k)!=provider['artifact'][k] for k in ('bytes','sha256'))
            or proof.get('verified_parts')!=len(provider['parts'])
            or proof.get('manifest_sha256')!=manifest_sha256):
        raise ValueError('Independent full archive/parts/manifest readback differs')
    return proof
