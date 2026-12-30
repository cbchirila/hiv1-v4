"""Verified source-name compatibility; checkpoint data are never rewritten here."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

REGISTRY = 'checkpoint_source_compatibility.json'


def _registry(root):
    path = Path(root) / REGISTRY
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('version') != 1:
        raise ValueError('Unknown checkpoint source-compatibility version')
    return data


def source_variants(source):
    """Current bytes plus byte-verified historical versions of this exact code.

    Any subsequent edit to the source disables its historical aliases. Existing
    data, parameters, package versions and other parts of each key still apply.
    """
    source = Path(source)
    current = source.read_bytes()
    registry = _registry(source.parent)
    record = registry.get('files', {}).get(source.name, {})
    if record.get('current_sha256') != hashlib.sha256(current).hexdigest():
        return [current]
    variants = [current]
    for version in record.get('versions', []):
        if 'source_zlib_base64' not in version:
            continue
        content = zlib.decompress(base64.b64decode(version['source_zlib_base64']))
        if hashlib.sha256(content).hexdigest() != version['sha256']:
            raise ValueError('Checkpoint source baseline checksum mismatch')
        if content not in variants:
            variants.append(content)
    baseline = source.with_name('step3_checkpoint_baseline.txt')
    if source.name.startswith('step3_') and baseline.is_file():
        previous = baseline.read_bytes()
        aliases = registry.get('module_aliases', {})
        def scientific(content):
            return ast.dump(ScientificCode(aliases).visit(ast.parse(content.decode('utf-8-sig'))))
        if any(scientific(content) == scientific(previous) for content in variants[1:]):
            if previous not in variants:
                variants.append(previous)
    return variants


class ScientificCode(ast.NodeTransformer):
    """The pre-existing display-only Step 3 migration, with module aliases."""
    def __init__(self, aliases=None):
        self.aliases = aliases or {}

    def visit_ImportFrom(self, node):
        node.module = self.aliases.get(node.module, node.module)
        if node.module in {'step0m_progress', 'step0l_checkpoint_signature'}:
            return None
        return node

    def visit_Import(self, node):
        for item in node.names:
            item.name = self.aliases.get(item.name, item.name)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            for old, new in self.aliases.items():
                node.value = node.value.replace(old, new)
        return node

    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id == 'progress' for t in node.targets):
            return None
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'signature' and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'sha256' and len(node.value.args) == 1
                and isinstance(node.value.args[0], ast.Call)
                and isinstance(node.value.args[0].func, ast.Name)
                and node.value.args[0].func.id == 'checkpoint_source_bytes'):
            node.value.args[0] = ast.parse('Path(__file__).read_bytes()', mode='eval').body
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == 'progress'):
            return None
        return self.generic_visit(node)


def checkpoint_source_bytes(source):
    return source_variants(source)[-1]


def source_profiles(root):
    """Legacy runner inventories, enabled only for the verified full source set."""
    root = Path(root)
    registry = _registry(root)
    records = registry.get('files', {})
    current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in root.glob('*.py') if p.is_file()}
    expected = {name: record['current_sha256'] for name, record in records.items()}
    if not expected or current != expected:
        return []
    # Receipt aliases may substitute historical input digests only when every
    # current input has exactly the approved bytes. Scientific edits still fail.
    for name, record in registry.get('receipt_inputs', {}).items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['current_sha256']:
            return []
    return registry.get('profiles', [])


def select_fingerprint_identity(identities, folder, name, total):
    """Select the most advanced compatible cache; preserve all other folders."""
    candidates = []
    for identity in identities:
        directory = Path(folder) / identity / name
        if not directory.exists():
            continue
        path = directory / 'manifest.json'
        if not path.is_file():
            raise ValueError(f'Existing cache has no manifest; preserved: {directory}')
        meta = json.loads(path.read_text(encoding='utf-8'))
        if (meta.get('identity') != identity or meta.get('total') != total
                or not isinstance(meta.get('rows'), int)
                or not 0 <= meta['rows'] <= total):
            raise ValueError(f'Incompatible cache manifest; preserved: {directory}')
        candidates.append((meta['rows'], identity))
    return max(candidates, key=lambda item: item[0])[1] if candidates else identities[0]
