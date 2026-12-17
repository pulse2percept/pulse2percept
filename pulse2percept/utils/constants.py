""":py:class:`~pulse2percept.utils.DT`,
   :py:class:`~pulse2percept.utils.MIN_AMP`,
   :py:class:`~pulse2percept.utils.MIN_CHARGE`,
   :py:class:`~pulse2percept.utils.MS_PER_S`,
   :py:class:`~pulse2percept.utils.UM_PER_MM`,
   :py:class:`~pulse2percept.utils.VIDEO_BLOCK_SIZE`,
   :py:class:`~pulse2percept.utils.ZORDER`"""
from ..units import Quantity, mm, ms, s, um

#: Stimuli without a time component are considered charge-balanced if no
#: electrode's current exceeds 10 picoamps (here expressed in microamps).
MIN_AMP = 1e-5

#: Stimuli with a time component are considered charge-balanced if no
#: electrode's net charge exceeds 10 femtocoulombs (here expressed in nC, i.e.
#: uA * ms).
MIN_CHARGE = 1e-5

#: Sampling time step (ms); defines the duration of the signal edge
#: transitions.
DT = 1e-3

#: Milliseconds per second.
MS_PER_S = Quantity(1, s).to_value(ms)

#: Microns per millimeter.
UM_PER_MM = Quantity(1, mm).to_value(um)

# Block size for saving videos: width/height must be divisible by 16 for most
# codecs to work
VIDEO_BLOCK_SIZE = 16

#: An enum specifying the zorder values to use in Matplotlib plots, ensuring
#: that foreground items (like implants) always appear on top of background
#: items (like axon maps).
ZORDER = {
    'front': 9999,
    'back': 0,
    'background': 1,
    'foreground': 50,
    'annotate': 2000
}
