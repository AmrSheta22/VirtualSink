"""Hash release files, excluding generated interpreter/test caches."""
import hashlib


def collect_sources(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*'))
            if p.is_file() and not {'.pytest_cache','__pycache__'}.intersection(p.relative_to(root).parts)
            and p.suffix not in {'.pyc','.pyo'}}
