"""Provider-backed alternatives to LocalBlockHooks; no frozen source edits."""
from pathlib import Path
import shutil

from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import (
    CELL_WALL, LocalBlockHooks, LocalNativeHooks, archive, immutable, read,
    require_closed, sha,
)


class ProviderBlockHooks(LocalBlockHooks):
    def __init__(self, *args, publisher, **kwargs):
        super().__init__(*args, **kwargs)
        if publisher.job_id != self.job['job_id'] or publisher.deadline > self.deadline:
            raise ValueError('Publisher must bind the exact job and its original deadline')
        self.publisher = publisher

    def reserve_job(self, started, job):
        if job != self.job or self.stop_requested():
            raise RuntimeError('Exact job and no STOP required')
        if read(started)['deadline_epoch'] > self.deadline + 1:
            raise ValueError('Entry initialization cannot extend whole-job budget')
        self.publisher.assert_new_job()
        scope = archive({name: self.directory / name for name in
                         ('JOB.json', 'REGISTRATION.json', 'STAGING.json')}, self.directory / 'JOB_SCOPE.tar')
        cap = self.staging['max_small_archive_bytes']
        immutable(self.directory / 'JOB_SCOPE_PROVIDER.json', self.publisher.publish(scope, 'scope', cap))
        immutable(self.directory / 'JOB_PROVIDER_RECEIPT.json', self.publisher.publish(started, 'reserved', cap))

    def _publish_provider(self, folder, files, label):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        cap = self.staging['max_result_archive_bytes']
        size = sum(path.stat().st_size for path in files.values())
        # Account for TAR headers and retain the explicitly frozen disk floor.
        if size > cap or shutil.disk_usage(folder).free < self.staging['min_free_bytes'] + size + 10240 + 2048 * len(files):
            raise OSError('Frozen result storage cap/floor')
        hashes = {name: sha(path) for name, path in files.items()}
        target = archive(files, folder / 'FULL_RESULT.tar')
        immutable(folder / 'INTENT.json', dict(files=hashes, sha256=sha(target), bytes=target.stat().st_size))
        proof = self.publisher.publish(target, label, cap, closeout=True)
        if any(sha(files[name]) != digest for name, digest in hashes.items()):
            raise ValueError('Evidence changed during provider publication')
        immutable(folder / 'PROVIDER.json', proof)
        return target, proof

    def persist_diagnostic(self, base, finished):
        base = Path(base)
        require_closed(base)
        files = self.output_files(base, diagnostic=True)
        files['DIAGNOSTIC_FINISHED.json'] = Path(finished)
        target, proof = self._publish_provider(base / 'delivery', files, 'offline_' + base.name)
        out = base / 'model_offline16'
        if not (out / 'RESULT.json').exists():
            return None
        immutable(out / 'PROVIDER_RECEIPT.json', proof)
        return dict(result_sha256=sha(out / 'RESULT.json'),
                    provider_receipt_sha256=sha(out / 'PROVIDER_RECEIPT.json'),
                    persistence_kind='ARCHIVE_MEMBER', archive_path=target.relative_to(base).as_posix(),
                    archive_prefix='offline_prefix', store='GOOGLE_DRIVE_API', provider_persisted=True)

    def native_hooks(self, matrix, remaining_seconds):
        self.matrix = matrix
        return ProviderNativeHooks(self)

    def persist_job(self, directory, finished):
        directory = Path(directory)
        # Explicit evidence allowlist. Never archive deployment, models, teacher
        # arrays, exchange/private or access tokens from staged symlink inputs.
        files = {path.name: path for path in directory.glob('*.json') if not path.is_symlink()}
        for tree in ('diagnostics', 'cases'):
            for base in (directory / tree).glob('*'):
                if not base.is_dir() or base.is_symlink():
                    continue
                require_closed(base)
                prefix = base.relative_to(directory).as_posix() + '/'
                files.update({prefix + name: path for name, path in self.output_files(base).items()})
                for delivery in ('delivery', 'native_delivery'):
                    for path in (base / delivery).glob('*'):
                        if path.is_file() and not path.is_symlink():
                            files[path.relative_to(directory).as_posix()] = path
        for path in (directory / 'matrix').rglob('*.json'):
            if path.is_file() and not path.is_symlink():
                files[path.relative_to(directory).as_posix()] = path
        files['JOB_FINISHED.json'] = Path(finished)
        _, proof = self._publish_provider(directory / 'closeout', files, 'job_closeout')
        immutable(directory / 'JOB_CLOSEOUT_PROVIDER.json', proof)


class ProviderNativeHooks(LocalNativeHooks):
    def reserve(self, started, base):
        parent, base = self.parent, Path(base)
        if parent.stop_requested():
            raise RuntimeError('STOP_NO_REPLAY')
        scope = read(base / 'NATIVE_CONTRACT.json')
        reserve = scope['technical_native_seconds_cap'] + scope['audit_seconds'] + scope['pack_seconds']
        if reserve != block_job.CELL_RESERVED_SECONDS:
            raise ValueError('Frozen per-cell reserve differs')
        if parent.clock() - parent.cells[base.name]['clock_start'] >= CELL_WALL:
            raise TimeoutError('Cell wall consumed before dispatch')
        marker = base / 'STUDENT_DISPATCH.json'
        immutable(marker, dict(root=scope['root'], model_sha256=scope['model_sha256'],
                  contract_sha256=sha(base / 'NATIVE_CONTRACT.json'), state='RESERVED_NOT_OPENED',
                  reservation_sha256=sha(started), matrix_contract_id=parent.matrix['contract_id']))
        proof = parent.publisher.publish(marker, base.name + '_reserved', parent.staging['max_small_archive_bytes'])
        immutable(base / 'STUDENT_DISPATCH_PROVIDER.json', proof)

    def persist(self, base, finished):
        parent, base = self.parent, Path(base)
        require_closed(base)
        files = parent.output_files(base)
        files['FINISHED.json'] = Path(finished)
        _, proof = parent._publish_provider(base / 'native_delivery', files, 'native_' + base.name)
        elapsed = parent.clock() - parent.cells[base.name]['clock_start']
        if elapsed > CELL_WALL:
            raise TimeoutError('Cell complete-operation wall exceeded; archived, no durable successor')
        immutable(base / 'NATIVE_PROVIDER_RECEIPT.json', dict(proof, case_id=base.name,
                  matrix_contract_id=parent.matrix['contract_id'], elapsed_seconds=elapsed,
                  reserved_native_seconds=block_job.CELL_RESERVED_SECONDS,
                  complete_operation_wall_seconds=CELL_WALL,
                  files={name: sha(path) for name, path in files.items()}))
