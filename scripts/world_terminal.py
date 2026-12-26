"""Operate a stand-alone library terminal. No Baddle instance, memory or training."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from world.room_link import DT, Room
from world.terminal import Terminal, key_contacts


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online",action="store_true",help="Allow public HTTPS queries.")
    args=cli.parse_args()
    with Room("terminal",network=args.online,visitor=True) as room:
        screen=Terminal(room.root,args.online)
        try:
            room.display=screen.tick()
            while room.proc.poll() is None:
                start=time.monotonic()
                sample=room.step()
                room.display=screen.tick(key_contacts(sample.query))
                time.sleep(max(0,DT-(time.monotonic()-start)))
        except ConnectionError:
            if room.proc.wait(timeout=2):
                raise
        finally:
            screen.close()


if __name__=="__main__":
    main()
