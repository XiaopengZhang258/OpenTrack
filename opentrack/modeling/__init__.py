# from .models.siamfc.tracker import Tracker as SiamFCTracker
from .models.u2tracker.tracker import Tracker as U2Tracker
from .models.omnitracker.tracker import Tracker as OmniTracker


__all__ = {
    # 'SiamFC': SiamFCTracker,
    'U2Tracker': U2Tracker,
    'OmniTracker': OmniTracker
}


def build_tracker(args, cfg, local_rank, global_rank, logger, tb_writer):
    tracker = __all__[cfg.MODEL.NAME](args, cfg, local_rank, global_rank, logger, tb_writer)
    return tracker


