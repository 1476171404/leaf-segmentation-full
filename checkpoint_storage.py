"""Atomic checkpoint writes and bounded periodic retention."""
import os
from pathlib import Path
import re
import shutil
import tempfile

import torch


def atomic_torch_save(state, filename):
    target=Path(filename).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    handle,temporary=tempfile.mkstemp(prefix='.'+target.name+'.',suffix='.tmp',dir=str(target.parent))
    try:
        with os.fdopen(handle,'wb') as stream:
            torch.save(state,stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,target)
    except BaseException as error:
        try:Path(temporary).unlink(missing_ok=True)
        except OSError:pass
        if not isinstance(error,Exception):raise
        free=shutil.disk_usage(target.parent).free/(1024**3)
        raise RuntimeError(f'Checkpoint write failed: {target}; free space={free:.2f} GiB. '
                           'Previous completed checkpoint was preserved. Check disk/quota/I/O.') from error


def save_selected_checkpoint(state, directory, epoch, is_best=False, name='checkpoint', periodic_keep=1):
    root=Path(directory).resolve()
    if periodic_keep<1:raise ValueError('periodic_keep must be at least 1.')
    targets=[]
    if is_best or name=='best_iou':targets.append(root/'best_iou_model.pth')
    if name=='best_sbd':targets.append(root/'best_sbd_model.pth')
    if not targets:targets.append(root/f'checkpoint_{epoch:04d}.pth')
    for target in targets:atomic_torch_save(state,target)
    # 仅在新周期文件写入成功后清理同目录旧周期文件；固定best与last不会被删除。
    if name=='checkpoint' and not is_best:
        histories=sorted((p for p in root.glob('checkpoint_*.pth')
                          if re.fullmatch(r'checkpoint_\d+\.pth',p.name)),
                         key=lambda p:int(p.stem.rsplit('_',1)[1]),reverse=True)
        for old in histories[periodic_keep:]:old.unlink()
    return targets
