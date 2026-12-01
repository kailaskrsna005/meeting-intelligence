"""Subprocess entry point; launched by BotManager, never starts another browser."""
import sys
from pathlib import Path
from bot_manager import BotManager, write_json


def main():
    folder, provider, status_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    manager = BotManager()
    manager._check_provider(provider)
    manager.current.update(state='analysing',capture_id=folder.name,provider=provider)
    original_update = manager.update
    def update(**values):
        original_update(**values)
        write_json(status_path,manager.status())
    manager.update = update
    manager._analyze(folder,provider)
    return 0 if manager.status()['state']=='done' else 1


if __name__=='__main__':
    sys.exit(main())
