"""Back the largest CPU fits with a reclaimable file under a Linux memory limit."""
import os
from pathlib import Path
import shutil
import sys


def has_memory_limit():
    """Find an existing cgroup v2 limit, including limits inherited from ancestors."""
    root = Path('/sys/fs/cgroup')
    for entry in Path('/proc/self/cgroup').read_text().splitlines():
        if entry.startswith('0::'):
            path = root / entry[3:].lstrip('/')
            for folder in (path, *path.parents):
                if not folder.is_relative_to(root):
                    break
                limit = folder / 'memory.max'
                if limit.is_file():
                    value = limit.read_text().strip()
                    if value.isdigit() and int(value) <= 64 * 2**30:
                        return True
    return False


def disk_command(command, out):
    """Limit the child only. Keep the original Python, CPU libraries and solver arguments."""
    if os.environ.get('N3_MEMORY') == 'plain':
        return command
    if not sys.platform.startswith('linux'):
        raise RuntimeError('The disk-backed long fits require Linux and libmemtier')
    scratch = Path(os.environ.get('N3_SCRATCH', out / 'scratch')).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    if any(c in str(scratch) for c in ',;:'):
        raise ValueError('Choose an N3_SCRATCH path without commas, semicolons or colons')
    if shutil.disk_usage(scratch).free < 256 * 2**30:
        raise RuntimeError(f'Allow 256 GiB of free disk space in {scratch}')
    prefix = []
    if not has_memory_limit():
        prefix = ['systemd-run', '--user', '--scope', '--quiet', '-p', 'MemoryMax=56G', '--']
    library = os.environ.get('N3_MEMTIER', 'libmemtier.so')
    return [*prefix, 'env', f'LD_PRELOAD={library}',
            f'MEMKIND_MEM_TIERS=KIND:FS_DAX,PATH:{scratch},RATIO:1;POLICY:STATIC_RATIO',
            *command, '--disk', str(scratch)]


def verify_storage(scratch):
    """Refuse a silently ignored preload or anonymous CPU buffers before the fit."""
    import jax.numpy as jnp
    if not has_memory_limit():
        raise RuntimeError('Run the disk-backed worker under a cgroup v2 limit of at most 64 GiB')
    probe = jnp.ones(2**20, dtype=jnp.float64).block_until_ready()
    address = probe.unsafe_buffer_pointer()
    for line in Path('/proc/self/maps').read_text().splitlines():
        bounds, mode, *rest = line.split(maxsplit=5)
        lo, hi = (int(x, 16) for x in bounds.split('-'))
        if lo <= address < hi and mode == 'rw-s' and rest[-1].startswith(str(scratch) + '/'):
            return
    raise RuntimeError('JAX CPU storage is not mapped to the scratch file. Check libmemtier and N3_SCRATCH')
