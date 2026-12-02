from typing import Dict

from backend.perception.situation import (
    VehicleSituation
)

from backend.perception.world_perception import (
    WorldPerception
)

from backend.world.world_model import (
    WorldModel
)

from backend.world.world_state import (
    WorldState
)


class PerceptionPipeline:
    """
    Coordinates world state and world model with
    the perception system.

    WorldState provides the current snapshot.

    WorldModel provides historical state information.

    WorldPerception performs the actual perception logic.
    """

    def __init__(
        self,
        world_model: WorldModel
    ):
        self.world_perception = WorldPerception(
            world_model=world_model
        )

    def assess(
        self,
        world_state: WorldState
    ) -> Dict[str, VehicleSituation]:
        """
        Assess all surrounding vehicles in the current
        world state using available historical information.
        """

        return self.world_perception.assess(
            world_state
        )