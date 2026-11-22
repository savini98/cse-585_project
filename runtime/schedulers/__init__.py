from .base import Scheduler
from .sequential import SequentialScheduler
from .fifo import FIFOScheduler

STRATEGIES = {"sequential": SequentialScheduler, "fifo": FIFOScheduler}
