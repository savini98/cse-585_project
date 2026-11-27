from .base import Scheduler
from .sequential import SequentialScheduler
from .fifo import FIFOScheduler
from .lrcf import LPTScheduler, LRCFScheduler
from .milp import MILPScheduler
from .cycleplan import CyclePlanScheduler

STRATEGIES = {"sequential": SequentialScheduler, "fifo": FIFOScheduler, "lrcf": LRCFScheduler,
              "lpt": LPTScheduler, "milp": MILPScheduler,
              "cycleplan": CyclePlanScheduler}
