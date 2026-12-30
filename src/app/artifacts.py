"""artifacts.py | 2026-11-03 | 独立模块产物的暂存、校验与发布 | Codex."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import time
from typing import Mapping

from .contracts import ModuleResult, RunContext, ValidationReport


def write_json(path: Path, value: Mapping[str, object]) -> None:
    """原子写入 UTF-8 JSON，避免中断后留下半个配置或清单。"""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def hash_file(path: Path) -> str:
    """分块计算 SHA-256，支持大 CSV 的完整性检查。"""
    digest = hashlib.sha256()
    with path.open('rb') as reader:
        while block := reader.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path, expected_module: str | None = None) -> dict[str, object]:
    """读取已发布清单并检查上游文件存在及目录边界，不比对内容哈希。"""
    if not path.is_file():
        raise FileNotFoundError(f'找不到上游 manifest：{path}')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('status') != 'SUCCEEDED':
        raise ValueError(f'上游产物未通过验收：{path}')
    if expected_module is not None and value.get('module') != expected_module:
        raise ValueError(f'上游模块应为 {expected_module!r}，实际为 {value.get("module")!r}')
    outputs = value.get('outputs')
    if not isinstance(outputs, list):
        raise ValueError(f'上游清单缺少 outputs：{path}')
    artifact_dir = path.parent.resolve()
    size_only = value.get('module') == 'preprocess' and value.get('output_validation') == 'size'
    for item in outputs:
        if not isinstance(item, dict) or not isinstance(item.get('path'), str):
            raise ValueError(f'上游清单包含无效输出项：{path}')
        if size_only:
            if type(item.get('bytes')) is not int or item['bytes'] < 0:
                raise ValueError(f'上游清单缺少有效输出大小：{path}；输出={item["path"]}')
        elif not isinstance(item.get('sha256'), str):
            raise ValueError(f'上游清单包含无效输出项：{path}')
        output_path = (artifact_dir / item['path']).resolve()
        if artifact_dir not in output_path.parents or not output_path.is_file():
            raise ValueError(f'上游输出缺失或越出产物目录：{item["path"]}')
        if size_only and output_path.stat().st_size != item['bytes']:
            raise ValueError(f'上游输出大小不符：{output_path}；清单字节数={item["bytes"]}')
    return value


def read_upstream(path: Path, module: str, *, expected_module: str | None = None) -> Path:
    """从清单读取身份一致且唯一的直接上游，保留旧清单的多依赖兼容。"""
    manifest = read_manifest(path, expected_module)
    dependencies = manifest.get('dependencies', [])
    if not isinstance(dependencies, list):
        raise ValueError(f'清单依赖必须为列表：{path}')
    matches = []
    for item in dependencies:
        if not isinstance(item, dict) or not isinstance(item.get('manifest'), str):
            raise ValueError(f'清单依赖格式无效：{path}；依赖={item!r}')
        source = Path(item['manifest'])
        if not source.is_absolute():
            raise ValueError(f'清单依赖必须为已发布的绝对路径：{path}；依赖={source}')
        upstream = read_manifest(source)
        if upstream['module'] == module:
            if upstream.get('dataset_id') != manifest.get('dataset_id'):
                raise ValueError(f'清单数据集身份不一致：{path}；依赖={source}')
            matches.append(source.resolve())
    if len(matches) != 1:
        raise ValueError(f'无法唯一溯源 {module}：{path}；候选={matches}')
    return matches[0]


class ProjectRunLock:
    """用原子目录创建串行化正式模块运行，绝不自动删除未知持有者。"""

    def __init__(self, project_root: Path) -> None:
        self.lock_dir = project_root / '.cafad-run.lock'
        self.owner_path = self.lock_dir / 'owner.json'
        self.owner = {'pid': os.getpid(), 'hostname': socket.gethostname(), 'started_at': time.time()}

    def __enter__(self) -> 'ProjectRunLock':
        self.lock_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.lock_dir.mkdir()
        except FileExistsError as exc:
            owner = '未知持有者'
            if self.owner_path.is_file():
                owner = self.owner_path.read_text(encoding='utf-8').strip()
            raise RuntimeError(f'已有正式模块运行锁，拒绝并发执行：{self.lock_dir}；持有者={owner}') from exc
        write_json(self.owner_path, self.owner)
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if not self.owner_path.is_file():
            return
        current = json.loads(self.owner_path.read_text(encoding='utf-8'))
        if current != self.owner:
            raise RuntimeError(f'运行锁持有者已变化，拒绝删除：{self.lock_dir}')
        self.owner_path.unlink()
        self.lock_dir.rmdir()


class ArtifactWorkspace:
    """在同一文件系统暂存模块产物，校验通过后原子发布。"""

    def __init__(self, final_dir: Path) -> None:
        self.final_dir = final_dir
        self.staging_dir = self.final_dir.parent / f'.{self.final_dir.name}.pending'

    def create(self) -> None:
        """创建唯一暂存目录，拒绝覆盖历史运行。"""
        if self.final_dir.exists() or self.staging_dir.exists():
            raise FileExistsError(f'自动分配的运行目录已存在：{self.final_dir}')
        self.staging_dir.mkdir(parents=True)

    def publish(self) -> None:
        """用目录改名发布已校验产物。"""
        self.staging_dir.replace(self.final_dir)

    def discard(self, reason: str) -> None:
        """保留失败诊断时由调用方写入；未发布暂存目录不作为输入。"""
        if self.staging_dir.exists():
            failure = self.staging_dir / 'failure.json'
            if not failure.exists():
                write_json(failure, {'status': 'FAILED', 'reason': reason})


def write_run_metadata(context: RunContext, global_values: Mapping[str, object], module_values: Mapping[str, object]) -> None:
    """持久化解析后的参数，便于下一模块和后续复现实验读取。"""
    write_json(context.staging_dir / 'resolved_config.json', {
        'global': dict(global_values),
        'module': dict(module_values),
        'module_name': context.module_name,
        'dataset_id': context.dataset_id,
        'dataset_name': context.dataset_name,
        'run_id': context.run_id,
        'run_timestamp': context.run_timestamp,
    })


def _output_entries(artifact_dir: Path, *, size_only: bool = False) -> list[dict[str, str | int]]:
    return [
        {'path': path.relative_to(artifact_dir).as_posix(), 'bytes': path.stat().st_size,
         **({} if size_only else {'sha256': hash_file(path)})}
        for path in sorted(artifact_dir.rglob('*'))
        if path.is_file() and path.name != 'manifest.json'
    ]


def write_manifest(context: RunContext, result: ModuleResult, report: ValidationReport) -> None:
    """枚举所有落盘文件及依赖，在发布前写入成功清单。"""
    write_json(context.staging_dir / 'validation.json', {'passed': True, 'checks': dict(report.checks)})
    write_json(context.staging_dir / 'summary.json', dict(result.summary))
    dependencies = []
    for path in result.dependencies:
        dependencies.append({'manifest': str(path.resolve()), 'sha256': hash_file(path)})
    size_only = context.module_name == 'preprocess'
    write_json(context.staging_dir / 'manifest.json', {
        'schema_version': 1,
        'status': 'SUCCEEDED',
        'module': context.module_name,
        'dataset_id': context.dataset_id,
        'dataset_name': context.dataset_name,
        'run_id': context.run_id,
        'dependencies': dependencies,
        'outputs': _output_entries(context.staging_dir, size_only=size_only),
        **({'output_validation': 'size'} if size_only else {}),
        'validation': 'validation.json',
    })


def refresh_manifest_outputs(manifest_path: Path) -> None:
    """在受控人工修订后按原清单口径刷新输出条目。"""
    if not manifest_path.is_file():
        raise FileNotFoundError(f'找不到 manifest：{manifest_path}')
    value = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('status') != 'SUCCEEDED':
        raise ValueError('只能刷新已成功发布运行的 manifest 输出哈希')
    size_only = value.get('module') == 'preprocess' and value.get('output_validation') == 'size'
    value['outputs'] = _output_entries(manifest_path.parent.resolve(), size_only=size_only)
    write_json(manifest_path, value)
