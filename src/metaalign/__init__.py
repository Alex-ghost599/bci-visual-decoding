"""Domain-general meta-learned alignment of a sensor modality to a frozen target space.

Nothing in this package knows about EEG. The interface is:

- a *source* signal ``x`` of shape (batch, sensors, time) with sensor coordinates
  ``coords`` (sensors, 3), any number and layout of sensors;
- *target* embeddings from a frozen foundation model (images, text, ...);
- *instances* (a subject, session, device, ...) whose unlabelled data are used
  to adapt the source encoder through explicit, zero-initialised *deltas*;
- label-free *inner objectives* and a cross-modal *outer* objective.

Domain plug-ins (datasets, montages, simulators) live outside this package.
"""

from metaalign.encoder import SourceEncoder, apply_deltas_to_input
from metaalign.context import ContextEncoder
from metaalign.meta import Episode, MetaConfig, adapt, outer_loss

__all__ = [
    "SourceEncoder", "apply_deltas_to_input", "ContextEncoder", "Episode", "MetaConfig", "adapt",
    "outer_loss",
]
