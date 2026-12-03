"""Operational free-space admission; scientific optimizer/math are unchanged."""
import shutil

class StoragePressure(RuntimeError):
    pass

def require_space(path,minimum_bytes=2*1024**3,usage=shutil.disk_usage):
    free=usage(path).free
    if free<minimum_bytes:
        raise StoragePressure(f'Shared storage headroom {free} bytes below {minimum_bytes}; preserve committed checkpoint and stop before new work')
    return free

def install(root,module):
    require_space(root)
    original_loss=module.legacy.language_loss
    def guarded_loss(*args,**kwargs):
        require_space(root)
        return original_loss(*args,**kwargs)
    module.legacy.language_loss=guarded_loss
    original_save=module.torch.save
    def guarded_save(*args,**kwargs):
        require_space(root)
        return original_save(*args,**kwargs)
    module.torch.save=guarded_save
