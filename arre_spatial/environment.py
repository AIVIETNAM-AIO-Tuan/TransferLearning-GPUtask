# -*- coding: utf-8 -*-
"""Stdlib-only preflight for the pinned 95b GPU notebook environment.

Call before importing arre_spatial.notebook.adapt (or Transformers). Package
clone cells import only __init__, so C2 can prepare the pin before model imports.
The strict Ver2 library gate still checks every runtime dependency afterwards.
"""
import importlib
import importlib.metadata
import subprocess
import sys


TRANSFORMERS_PIN = '5.22.1'


def _installed_version():
    try:
        return importlib.metadata.version('transformers')
    except importlib.metadata.PackageNotFoundError:
        return None


def ensure_transformers(log=print):
    """Install the known pin only while Transformers is absent from this process.

    Never replace files underneath an already imported version. A partial import
    also requires restart because deleting sys.modules cannot reset its users.
    No dependencies are upgraded, and an unsuccessful install is a hard failure.
    """
    before = _installed_version()
    loaded = any(k == 'transformers' or k.startswith('transformers.') for k in sys.modules)
    module = sys.modules.get('transformers')
    loaded_version = getattr(module, '__version__', None) if loaded else None
    if loaded and (loaded_version != TRANSFORMERS_PIN or before != TRANSFORMERS_PIN):
        raise RuntimeError(
            f'transformers da nap {loaded_version!r}, ban tren dia {before!r}; can {TRANSFORMERS_PIN}. '
            'Runtime > Restart session roi Run all de cai pin truoc khi import; KHONG cai de trong phien nay.')
    changed = before != TRANSFORMERS_PIN
    if changed:
        log(f'95b: cai transformers=={TRANSFORMERS_PIN} (--no-deps) truoc khi import')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                        f'transformers=={TRANSFORMERS_PIN}'], check=True)
        importlib.invalidate_caches()
    after = _installed_version()
    if after != TRANSFORMERS_PIN:
        raise RuntimeError(
            f'transformers tren dia {after!r} != pin {TRANSFORMERS_PIN} sau preflight -> DUNG. '
            'Runtime > Restart session roi Run all; khong bo qua cong thu vien.')
    log(f'95b: transformers {after} ({"da nap dung pin" if loaded else "chua import"})')
    return dict(required=TRANSFORMERS_PIN, installed_before=before, installed_after=after,
                loaded_before=loaded_version, installed=changed)
