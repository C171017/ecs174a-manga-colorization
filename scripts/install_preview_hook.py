"""Install the delivery wrapper without changing trainer/checkpoint code hashes."""
from pathlib import Path
import hashlib

def install(root, hook, runner, launcher):
    root=Path(root);p=root/'tinycnn_c/run.py';source=p.read_text()
    inserted='        from preview_completion_hook import wait_for_preview_delivery\n        wait_for_preview_delivery(out, deadline)\n'
    if inserted in source:
        backup=p.with_suffix('.py.before-preview-sync')
        if not backup.exists() or source.replace(inserted,'',1)!=backup.read_text():
            raise ValueError('Concurrent trainer changes; refusing to restore backup')
        source=backup.read_text();p.write_text(source)
    launcher=Path(launcher);text=launcher.read_text()
    original='-m tinycnn_c.run train';replacement='-m manga_sync_runner train'
    if original in text:
        backup=launcher.with_suffix(launcher.suffix+'.before-preview-sync')
        if not backup.exists():backup.write_text(text)
        launcher.write_text(text.replace(original,replacement))
    elif replacement not in text:raise ValueError('Owned training command not found')
    (root/'preview_completion_hook.py').write_text(hook)
    (root/'manga_sync_runner.py').write_text(runner)
    return {'installed':True,'trainer_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'launcher':str(launcher),'original_trainer_preserved':True}
