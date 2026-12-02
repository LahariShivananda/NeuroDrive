import math

import streamlit as st
import streamlit.components.v1 as components

from backend.runtime.runtime import NeuroDriveRuntime
from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)
from backend.tracking.vehicle_tracker import VehicleTracker
from backend.tracking.vehicle_registry import VehicleRegistry
from backend.world.world_model import WorldModel
from backend.world.world_pipeline import WorldPipeline
from backend.risk.risk_engine import (
    get_primary_threat,
    risk_priority
)

from simulation.scenarios import (
    create_front_vehicle_scenario,
    create_rear_vehicle_scenario,
    create_oncoming_vehicle_scenario,
    create_crossing_vehicle_scenario,
    create_multiple_vehicle_scenario
)
from simulation.data_scenario import create_data_driven_scenario


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="NeuroDrive | V2V Safety System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .neuro-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }

    .neuro-subtitle {
        font-size: 1rem;
        opacity: 0.70;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.25rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
    }

    .status-card {
        padding: 1rem;
        border-radius: 0.7rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 0.75rem;
    }

    .vehicle-id {
        font-size: 1.05rem;
        font-weight: 650;
    }

    .small-label {
        font-size: 0.78rem;
        opacity: 0.65;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Scenario factory
# ------------------------------------------------------------

SCENARIOS = {
    "Front Vehicle": create_front_vehicle_scenario,
    "Rear Vehicle": create_rear_vehicle_scenario,
    "Oncoming Vehicle": create_oncoming_vehicle_scenario,
    "Crossing Vehicle": create_crossing_vehicle_scenario,
    "Multiple Vehicles": create_multiple_vehicle_scenario,

    "Data — Highway": lambda: create_data_driven_scenario(
        "data/scenarios/highway.csv"
    ),
    "Data — Intersection": lambda: create_data_driven_scenario(
        "data/scenarios/intersection.csv"
    ),
    "Data — Traffic Signal": lambda: create_data_driven_scenario(
        "data/scenarios/traffic_signal.csv"
    ),
    "Data — City Road": lambda: create_data_driven_scenario(
        "data/scenarios/city_road.csv"
    )
}

# ------------------------------------------------------------
# 2D V2V traffic visualization
# ------------------------------------------------------------

def render_traffic_view(
    scenario,
    result=None,
    runtime=None
):
    """
    Render a 2D top-down V2V traffic view.

    Coordinates follow the NeuroDrive convention:
        +x = front
        -x = rear
        +y = left
        -y = right

    Vehicle positions and risk levels come from the
    existing simulation/runtime objects.
    """

    # --------------------------------------------------------
    # Determine vehicles to display
    # --------------------------------------------------------

    if result is not None and runtime is not None:

        vehicles = runtime.world_pipeline.get_world_vehicles()

    else:

        vehicles = scenario.vehicles

    # --------------------------------------------------------
    # Risk mapping
    # --------------------------------------------------------

    risk_levels = {}

    if result is not None:

        risk_levels = {
            vehicle_id: decision.final_risk.value
            for vehicle_id, decision
            in result.decisions.items()
        }

    # --------------------------------------------------------
    # Display dimensions
    # --------------------------------------------------------

    width = 1100
    height = 500

    center_x = 550
    center_y = 250

    # --------------------------------------------------------
    # Determine coordinate scale
    # --------------------------------------------------------

    scenario_name = scenario.name.lower()
    is_city_road = "city_road" in scenario_name
    is_highway = "highway" in scenario_name

    if is_city_road:
        # City-road replay uses an ego-relative moving window. This keeps
        # the two separated junctions visible instead of compressing them
        # with traffic that is hundreds of metres away.
        ego_world_x = scenario.ego.position[0]
        view_min_x = ego_world_x - 110.0
        view_max_x = ego_world_x + 210.0
        scale_x = 980.0 / (view_max_x - view_min_x)
        scale_y = 160.0 / 55.0
        scale = min(scale_x, scale_y)
    elif is_highway:
        # Highway replay uses an ego-relative longitudinal window so the
        # divided four-lane road remains readable at highway speed.
        ego_world_x = scenario.ego.position[0]
        view_min_x = ego_world_x - 120.0
        view_max_x = ego_world_x + 180.0
        scale_x = 980.0 / (view_max_x - view_min_x)
        scale_y = 160.0 / 16.0
        scale = min(scale_x, scale_y)
    else:
        all_x = [scenario.ego.position[0]]
        all_y = [scenario.ego.position[1]]

        for vehicle in vehicles:
            if vehicle.position is not None:
                all_x.append(vehicle.position[0])
                all_y.append(vehicle.position[1])

        max_x = max(max(abs(value) for value in all_x), 30.0)
        max_y = max(max(abs(value) for value in all_y), 20.0)
        scale_x = 420 / max_x
        scale_y = 170 / max_y
        scale = min(scale_x, scale_y)

    # --------------------------------------------------------
    # Coordinate conversion
    # --------------------------------------------------------

    def to_svg(position):
        x, y = position

        if is_city_road:
            return (
                40 + (x - view_min_x) * scale,
                center_y - y * scale
            )

        if is_highway:
            x = x - scenario.ego.position[0]
            y = y - scenario.ego.position[1]

        return (
            center_x + x * scale,
            center_y - y * scale
        )

    # --------------------------------------------------------
    # Risk styling
    # --------------------------------------------------------

    risk_colors = {
        "LOW": "#22c55e",
        "MEDIUM": "#f59e0b",
        "HIGH": "#f97316",
        "CRITICAL": "#ef4444"
    }

    # --------------------------------------------------------
    # SVG elements
    # --------------------------------------------------------

    svg_elements = []

    # Background
    svg_elements.append(
        f"""
        <rect
            x="0"
            y="0"
            width="{width}"
            height="{height}"
            rx="16"
            fill="#0b0f14"
            stroke="#26313d"
            stroke-width="1"
        />
        """
    )

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    for x in range(
        int(center_x - 500),
        int(center_x + 501),
        50
    ):

        svg_elements.append(
            f"""
            <line
                x1="{x}"
                y1="50"
                x2="{x}"
                y2="450"
                stroke="#18212b"
                stroke-width="1"
            />
            """
        )

    for y in range(
        50,
        451,
        50
    ):

        svg_elements.append(
            f"""
            <line
                x1="40"
                y1="{y}"
                x2="1060"
                y2="{y}"
                stroke="#18212b"
                stroke-width="1"
            />
            """
        )

    # --------------------------------------------------------
    # Road
    # --------------------------------------------------------

    if is_highway:
        road_top = center_y - 112
        road_bottom = center_y + 112
    else:
        road_top = center_y - 105
        road_bottom = center_y + 105

    svg_elements.append(
        f"""
        <rect
            x="40"
            y="{road_top}"
            width="1020"
            height="{road_bottom - road_top}"
            rx="8"
            fill="#111820"
            stroke="#26313d"
            stroke-width="1"
        />
        """
    )

    # --------------------------------------------------------
    # Divided four-lane highway
    # --------------------------------------------------------

    if is_highway:
        # Highway geometry:
        #   ego direction:     y = -1.75, -5.25
        #   opposite direction: y = +1.75, +5.25
        # The gap between the two inner lanes is the median.
        lane_y = [-7.0, -3.5, 10.5, 14.0]

        for world_y in lane_y:
            svg_y = center_y - (
                world_y - scenario.ego.position[1]
            ) * scale

            svg_elements.append(
                f"""
                <line
                    x1="40"
                    y1="{svg_y:.1f}"
                    x2="1060"
                    y2="{svg_y:.1f}"
                    stroke="#475569"
                    stroke-width="1.5"
                    stroke-dasharray="12 10"
                    opacity="0.72"
                />
                """
            )

        inner_top = center_y - (
            10.5 - scenario.ego.position[1]
        ) * scale
        inner_bottom = center_y - (
            -10.5 - scenario.ego.position[1]
        ) * scale

        median_top = min(inner_top, inner_bottom)
        median_bottom = max(inner_top, inner_bottom)

        svg_elements.append(
            f"""
            <rect
                x="40"
                y="{median_top:.1f}"
                width="1020"
                height="{median_bottom - median_top:.1f}"
                fill="#0b1118"
                opacity="0.96"
            />
            <line
                x1="40"
                y1="{center_y:.1f}"
                x2="1060"
                y2="{center_y:.1f}"
                stroke="#94a3b8"
                stroke-width="2"
                stroke-dasharray="18 12"
                opacity="0.65"
            />
            <text
                x="550"
                y="{center_y + 4:.1f}"
                fill="#64748b"
                font-size="9"
                font-weight="600"
                text-anchor="middle"
            >
                MEDIAN
            </text>
            <text
                x="70"
                y="{center_y - 72:.1f}"
                fill="#94a3b8"
                font-size="11"
                font-weight="700"
            >
                OPPOSITE CARRIAGEWAY ←
            </text>
            <text
                x="70"
                y="{center_y + 86:.1f}"
                fill="#94a3b8"
                font-size="11"
                font-weight="700"
            >
                EGO CARRIAGEWAY →
            </text>
            """
        )

    # --------------------------------------------------------
    # Cross road for intersection-based scenarios
    # --------------------------------------------------------

    if (
        "intersection" in scenario_name
        or "traffic_signal" in scenario_name
    ):

        cross_road_left = center_x - 105
        cross_road_right = center_x + 105

        svg_elements.append(
            f"""
            <rect
                x="{cross_road_left}"
                y="50"
                width="{cross_road_right - cross_road_left}"
                height="400"
                fill="#111820"
                stroke="#26313d"
                stroke-width="1"
            />
            """

        )

        svg_elements.append(
            f"""
            <line
                x1="{center_x}"
                y1="50"
                x2="{center_x}"
                y2="450"
                stroke="#64748b"
                stroke-width="2"
                stroke-dasharray="14 12"
                opacity="0.65"
            />
            """
        )

    if not is_highway:
        svg_elements.append(
            f"""
            <line
                x1="40"
                y1="{center_y}"
                x2="1060"
                y2="{center_y}"
                stroke="#64748b"
                stroke-width="2"
                stroke-dasharray="14 12"
                opacity="0.65"
            />
            """
        )

    # --------------------------------------------------------
    # City-road side streets / T-junctions
    # --------------------------------------------------------
    # The city-road dataset contains a small number of vehicles
    # approaching the main road from side streets. They approach
    # slowly, wait for a gap, and then merge into the eastbound
    # main-road lane when their replay trajectory permits it.
    if "city_road" in scenario_name:
        road_top = center_y - 105
        road_bottom = center_y + 105

        for junction_x, label in [(200.0, "FIRST SIDE-ROAD JUNCTION"),
                                  (360.0, "SECOND SIDE-ROAD JUNCTION")]:
            junction_svg_x, _ = to_svg((junction_x, 0.0))
            side_width = 64
            side_left = junction_svg_x - side_width / 2

            # Upper approach.
            svg_elements.append(
                f"""
                <rect
                    x="{side_left:.1f}"
                    y="50"
                    width="{side_width}"
                    height="{road_top - 50:.1f}"
                    fill="#111820"
                    stroke="#26313d"
                    stroke-width="1"
                />
                <line
                    x1="{junction_svg_x:.1f}"
                    y1="58"
                    x2="{junction_svg_x:.1f}"
                    y2="{road_top - 8:.1f}"
                    stroke="#64748b"
                    stroke-width="2"
                    stroke-dasharray="12 10"
                    opacity="0.65"
                />
                """
            )

            # Lower approach.
            svg_elements.append(
                f"""
                <rect
                    x="{side_left:.1f}"
                    y="{road_bottom:.1f}"
                    width="{side_width}"
                    height="{450 - road_bottom:.1f}"
                    fill="#111820"
                    stroke="#26313d"
                    stroke-width="1"
                />
                <line
                    x1="{junction_svg_x:.1f}"
                    y1="{road_bottom + 8:.1f}"
                    x2="{junction_svg_x:.1f}"
                    y2="442"
                    stroke="#64748b"
                    stroke-width="2"
                    stroke-dasharray="12 10"
                    opacity="0.65"
                />
                """
            )

            # Small directional arrows showing vehicles approaching
            # the main road from both sides.
            svg_elements.append(
                f"""
                <line
                    x1="{junction_svg_x:.1f}"
                    y1="{road_top - 42:.1f}"
                    x2="{junction_svg_x:.1f}"
                    y2="{road_top - 14:.1f}"
                    stroke="#94a3b8"
                    stroke-width="2"
                />
                <polygon
                    points="{junction_svg_x - 5:.1f},{road_top - 19:.1f}
                            {junction_svg_x + 5:.1f},{road_top - 19:.1f}
                            {junction_svg_x:.1f},{road_top - 10:.1f}"
                    fill="#94a3b8"
                />

                <line
                    x1="{junction_svg_x:.1f}"
                    y1="{road_bottom + 42:.1f}"
                    x2="{junction_svg_x:.1f}"
                    y2="{road_bottom + 14:.1f}"
                    stroke="#94a3b8"
                    stroke-width="2"
                />
                <polygon
                    points="{junction_svg_x - 5:.1f},{road_bottom + 19:.1f}
                            {junction_svg_x + 5:.1f},{road_bottom + 19:.1f}
                            {junction_svg_x:.1f},{road_bottom + 10:.1f}"
                    fill="#94a3b8"
                />
                """
            )

        # City-road labels.
        svg_elements.append(
            f"""
            <text
                x="75"
                y="125"
                fill="#94a3b8"
                font-size="11"
                font-weight="600"
            >
                SEPARATED SIDE-ROAD JUNCTIONS
            </text>

            <text
                x="75"
                y="{center_y + 72}"
                fill="#94a3b8"
                font-size="11"
                font-weight="600"
            >
                MAIN ROAD — HIGHER SPEED
            </text>

            <text
                x="75"
                y="{center_y - 120}"
                fill="#64748b"
                font-size="10"
            >
                SIDE-ROAD VEHICLES — SLOW APPROACH / WAIT / MERGE
            </text>
            """
        )

        # --------------------------------------------------------
    # Two-way lane indicators for intersection scenarios
    # --------------------------------------------------------

    scenario_name = scenario.name.lower()

    if (
        "intersection" in scenario_name
        or "traffic_signal" in scenario_name
    ):

        svg_elements.append(
            f"""
            <text
                x="120"
                y="{center_y - 34}"
                fill="#94a3b8"
                font-size="11"
                font-weight="600"
            >
                ONCOMING LANE ←
            </text>

            <text
                x="120"
                y="{center_y + 48}"
                fill="#94a3b8"
                font-size="11"
                font-weight="600"
            >
                EGO LANE →
            </text>
            """
        )

    # Coordinate axes
    svg_elements.append(
        f"""
        <line
            x1="{center_x}"
            y1="55"
            x2="{center_x}"
            y2="445"
            stroke="#334155"
            stroke-width="1"
            stroke-dasharray="4 8"
        />

        <text
            x="1015"
            y="235"
            fill="#94a3b8"
            font-size="12"
            text-anchor="middle"
        >
            FRONT +X
        </text>

        <text
            x="85"
            y="235"
            fill="#94a3b8"
            font-size="12"
            text-anchor="middle"
        >
            REAR -X
        </text>
        """
    )

    # --------------------------------------------------------
    # Direction indicator
    # --------------------------------------------------------

    svg_elements.append(
        """
        <text
            x="75"
            y="75"
            fill="#64748b"
            font-size="12"
        >
            +Y = LEFT
        </text>

        <text
            x="75"
            y="95"
            fill="#64748b"
            font-size="12"
        >
            -Y = RIGHT
        </text>
        """
    )

    if is_highway:
        svg_elements.append(
            f"""
            <text
                x="75"
                y="125"
                fill="#94a3b8"
                font-size="11"
                font-weight="600"
            >
                DIVIDED HIGHWAY — 2 LANES EACH DIRECTION
            </text>
            <text
                x="75"
                y="145"
                fill="#64748b"
                font-size="10"
            >
                OPPOSITE-CARRIAGEWAY TRAFFIC IS SEPARATED BY MEDIAN
            </text>
            """
        )

    # --------------------------------------------------------
    # Ego vehicle
    # --------------------------------------------------------

    ego_x, ego_y = to_svg(
        scenario.ego.position
    )

    ego_heading = scenario.ego.heading

    heading_rad = math.radians(
        ego_heading
    )

    ego_arrow_x = (
        ego_x
        + 30 * math.cos(heading_rad)
    )

    ego_arrow_y = (
        ego_y
        - 30 * math.sin(heading_rad)
    )

    svg_elements.append(
        f"""
        <circle
            cx="{ego_x:.1f}"
            cy="{ego_y:.1f}"
            r="24"
            fill="#38bdf8"
            opacity="0.12"
        />

        <circle
            cx="{ego_x:.1f}"
            cy="{ego_y:.1f}"
            r="12"
            fill="#38bdf8"
            stroke="#e0f2fe"
            stroke-width="2"
        />

        <line
            x1="{ego_x:.1f}"
            y1="{ego_y:.1f}"
            x2="{ego_arrow_x:.1f}"
            y2="{ego_arrow_y:.1f}"
            stroke="#38bdf8"
            stroke-width="4"
            stroke-linecap="round"
        />

        <text
            x="{ego_x:.1f}"
            y="{ego_y + 42:.1f}"
            fill="#e0f2fe"
            font-size="13"
            font-weight="700"
            text-anchor="middle"
        >
            EGO
        </text>

        <text
            x="{ego_x:.1f}"
            y="{ego_y + 58:.1f}"
            fill="#7dd3fc"
            font-size="11"
            text-anchor="middle"
        >
            {ego_heading:.0f}°
        </text>
        """
    )

    # --------------------------------------------------------
    # Other vehicles
    # --------------------------------------------------------

    for vehicle in vehicles:

        if vehicle.position is None:
            continue

        vehicle_x, vehicle_y = to_svg(
            vehicle.position
        )

        vehicle_id = vehicle.vehicle_id

        risk = risk_levels.get(
            vehicle_id,
            "UNASSESSED"
        )

        risk_color = risk_colors.get(
            risk,
            "#64748b"
        )

        heading = (
            vehicle.heading
            if vehicle.heading is not None
            else 0.0
        )

        heading_rad = math.radians(
            heading
        )

        arrow_length = 24

        arrow_x = (
            vehicle_x
            + arrow_length
            * math.cos(heading_rad)
        )

        arrow_y = (
            vehicle_y
            - arrow_length
            * math.sin(heading_rad)
        )

        # ----------------------------------------------------
        # Risk halo
        # ----------------------------------------------------

        halo = ""

        if risk in ("HIGH", "CRITICAL"):

            halo = f"""
            <circle
                cx="{vehicle_x:.1f}"
                cy="{vehicle_y:.1f}"
                r="27"
                fill="{risk_color}"
                opacity="0.18"
            />
            """

        # ----------------------------------------------------
        # Vehicle
        # ----------------------------------------------------

        svg_elements.append(
            f"""
            {halo}

            <circle
                cx="{vehicle_x:.1f}"
                cy="{vehicle_y:.1f}"
                r="10"
                fill="{risk_color}"
                stroke="#f8fafc"
                stroke-width="1.5"
            />

            <line
                x1="{vehicle_x:.1f}"
                y1="{vehicle_y:.1f}"
                x2="{arrow_x:.1f}"
                y2="{arrow_y:.1f}"
                stroke="{risk_color}"
                stroke-width="2.5"
                stroke-linecap="round"
            />
            """
        )

        # ----------------------------------------------------
        # Labels only for significant threats
        # ----------------------------------------------------

        if risk == "CRITICAL":

            svg_elements.append(
                f"""
                <text
                    x="{vehicle_x:.1f}"
                    y="{vehicle_y - 20:.1f}"
                    fill="#f8fafc"
                    font-size="11"
                    font-weight="700"
                    text-anchor="middle"
                >
                    {vehicle_id}
                </text>

                <text
                    x="{vehicle_x:.1f}"
                    y="{vehicle_y + 23:.1f}"
                    fill="{risk_color}"
                    font-size="9"
                    font-weight="700"
                    text-anchor="middle"
                >
                    {risk}
                </text>
                """
            )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    legend_items = [
        ("#38bdf8", "EGO"),
        ("#22c55e", "LOW"),
        ("#f59e0b", "MEDIUM"),
        ("#f97316", "HIGH"),
        ("#ef4444", "CRITICAL")
    ]

    legend_x = 350

    for index, (color, label) in enumerate(
        legend_items
    ):

        x = legend_x + index * 125

        svg_elements.append(
            f"""
            <circle
                cx="{x}"
                cy="475"
                r="6"
                fill="{color}"
            />

            <text
                x="{x + 12}"
                y="479"
                fill="#94a3b8"
                font-size="11"
            >
                {label}
            </text>
            """
        )

    # --------------------------------------------------------
    # Build SVG
    # --------------------------------------------------------

    svg = f"""
    <svg
        width="100%"
        viewBox="0 0 {width} {height}"
        xmlns="http://www.w3.org/2000/svg"
    >
        {''.join(svg_elements)}
    </svg>
    """

    components.html(
        svg,
        height=520,
        scrolling=False
    )

# ------------------------------------------------------------
# Relative simulation stepping
# ------------------------------------------------------------

def advance_scenario(scenario, time_step):
    """
    Advance the scenario in the ego-relative coordinate frame.

    Scenario positions represent the position of each vehicle
    relative to the ego vehicle.

    Therefore:

        relative_velocity =
            target_velocity - ego_velocity

    This keeps simulation movement consistent with the
    relative-motion and TTC calculations used by NeuroDrive.
    """

    ego_velocity = scenario.ego.velocity

    for vehicle in scenario.vehicles:

        if vehicle.position is None:
            continue

        relative_velocity = (
            vehicle.velocity[0] - ego_velocity[0],
            vehicle.velocity[1] - ego_velocity[1]
        )

        vehicle.position = (
            vehicle.position[0]
            + relative_velocity[0] * time_step,

            vehicle.position[1]
            + relative_velocity[1] * time_step
        )    



# ------------------------------------------------------------
# Runtime construction
# ------------------------------------------------------------

def create_runtime(scenario):
    """
    Build a fresh NeuroDrive runtime for a scenario.

    The UI uses the existing backend pipeline without
    duplicating any safety-processing logic.
    """

    messages = [
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
        for vehicle in scenario.vehicles
    ]

    communication = SimulationCommunicationAdapter(
        messages=messages
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry()

    world_model = WorldModel()

    return NeuroDriveRuntime(
        WorldPipeline(
            communication=communication,
            tracker=tracker,
            registry=registry,
            world_model=world_model,
            ego=scenario.ego
        )
    )

# ------------------------------------------------------------
# Simulation cycle
# ------------------------------------------------------------

def run_simulation_step():
    """
    Advance the simulation by one step and process a fresh
    NeuroDrive safety cycle.

    If a predicted critical collision falls within the next
    simulation step, advance only up to that event and pause
    automatically at the collision point.
    """

    scenario = st.session_state.scenario
    time_step = st.session_state.time_step

    current_time = st.session_state.simulation_time

    # Use the latest safety result to determine whether a
    # predicted critical collision occurs during this step.
    current_result = st.session_state.cycle_result

    effective_step = time_step
    collision_event = False

    if current_result is not None:

        collision_times = []

        for threat in current_result.threats.values():

            if (
                threat.risk_level.value == "CRITICAL"
                and threat.minimum_distance <= 3.0
                and threat.time_to_closest_approach > 0
            ):
                collision_time = (
                    current_time +
                    threat.time_to_closest_approach
                )

                if (
                    collision_time > current_time
                    and
                    collision_time <= current_time + time_step
                ):
                    collision_times.append(
                        threat.time_to_closest_approach
                    )

        if collision_times:

            # Stop exactly at the earliest predicted
            # collision event.
            effective_step = min(collision_times)

            collision_event = True

    # Data-driven scenarios are authoritative: advance to the
    # next trajectory frame instead of generating a synthetic step.
    if hasattr(scenario, "advance_data"):
        if not scenario.advance_data():
            st.session_state.simulation_running = False
            st.session_state.simulation_status = (
                "Replay complete — final trajectory frame reached"
            )
            return

        st.session_state.simulation_time = (
            scenario.current_timestamp
        )

    else:
        # Existing analytical simulation scenarios continue to use
        # the ego-relative simulator and collision-event handling.
        advance_scenario(
            scenario,
            effective_step
        )

        st.session_state.simulation_time = round(
            current_time + effective_step,
            3
        )

    # Rebuild the runtime from the current simulated state.
    runtime = create_runtime(scenario)

    result = runtime.process_cycle()

    st.session_state.runtime = runtime
    st.session_state.cycle_result = result

    # Automatically pause when the predicted collision
    # point has been reached.
    if collision_event:

        st.session_state.simulation_running = False

        st.session_state.simulation_status = (
            "Collision point reached — simulation paused"
        )

    else:

        st.session_state.simulation_status = (
            "Simulation running"
        )

# ------------------------------------------------------------
# Live safety status
# ------------------------------------------------------------

def render_live_safety_status(result):
    st.markdown(
        '<div class="section-title">Live Safety Status</div>',
        unsafe_allow_html=True
    )

    if result is None:
        metric1, metric2, metric3, metric4, metric5 = st.columns(5)

        with metric1:
            st.metric("CRITICAL", 0)

        with metric2:
            st.metric("HIGH", 0)

        with metric3:
            st.metric("MEDIUM", 0)

        with metric4:
            st.metric("LOW", 0)

        with metric5:
            st.metric(
                "Simulation Time",
                f"{st.session_state.simulation_time:.2f} s"
            )

        st.info(
            "System ready — run a safety cycle to begin assessment."
        )

        return

    # --------------------------------------------------------
    # Count risk levels
    # --------------------------------------------------------

    risk_counts = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0
    }

    for decision in result.decisions.values():

        risk = decision.final_risk.value

        if risk in risk_counts:
            risk_counts[risk] += 1

    # --------------------------------------------------------
    # Risk summary
    # --------------------------------------------------------

    metric1, metric2, metric3, metric4, metric5 = st.columns(5)

    with metric1:
        st.metric(
            "CRITICAL",
            risk_counts["CRITICAL"]
        )

    with metric2:
        st.metric(
            "HIGH",
            risk_counts["HIGH"]
        )

    with metric3:
        st.metric(
            "MEDIUM",
            risk_counts["MEDIUM"]
        )

    with metric4:
        st.metric(
            "LOW",
            risk_counts["LOW"]
        )

    with metric5:
        st.metric(
            "Simulation Time",
            f"{st.session_state.simulation_time:.2f} s"
        )

    # --------------------------------------------------------
    # Determine highest active collision risk
    # --------------------------------------------------------

    priority = [
        "CRITICAL",
        "HIGH",
        "MEDIUM"
    ]

    active_risk = None
    active_vehicle_id = None

    for risk_level in priority:

        for vehicle_id, decision in result.decisions.items():

            if decision.final_risk.value == risk_level:

                active_risk = risk_level
                active_vehicle_id = vehicle_id
                break

        if active_risk is not None:
            break

    # --------------------------------------------------------
    # Elevated-risk presentation
    # --------------------------------------------------------

    if active_risk is not None:

        situation = result.situations.get(
            active_vehicle_id
        )

        threat = result.threats.get(
            active_vehicle_id
        )

        alert = result.alerts.get(
            active_vehicle_id
        )

        motion = (
            situation.motion_relation.value
            if situation
            else "UNKNOWN"
        )

        if threat:

            ttc = (
                f"{threat.time_to_closest_approach:.2f} s"
            )

            closest = (
                f"{threat.minimum_distance:.2f} m"
            )

        else:

            ttc = "N/A"
            closest = "N/A"

        alert_level = (
            alert.alert_level.value
            if alert
            else "NONE"
        )

        if active_risk == "CRITICAL":

            st.error(
                f"🔴 **CRITICAL THREAT — {active_vehicle_id}**  \n"
                f"{motion.replace('_', ' ').title()} vehicle detected · "
                f"TTC **{ttc}** · "
                f"Closest approach **{closest}** · "
                f"Alert **{alert_level}**"
            )

        elif active_risk == "HIGH":

            st.warning(
                f"🟠 **HIGH RISK — {active_vehicle_id}**  \n"
                f"{motion.replace('_', ' ').title()} vehicle detected · "
                f"TTC **{ttc}** · "
                f"Closest approach **{closest}** · "
                f"Alert **{alert_level}**"
            )

        else:

            st.warning(
                f"🟡 **MEDIUM RISK — {active_vehicle_id}**  \n"
                f"{motion.replace('_', ' ').title()} vehicle detected · "
                f"TTC **{ttc}** · "
                f"Closest approach **{closest}** · "
                f"Alert **{alert_level}**"
            )

        return

    # --------------------------------------------------------
    # No elevated collision risk:
    # surface proximity context instead of an arbitrary
    # "SYSTEM CLEAR — vehicle_id" message.
    # --------------------------------------------------------

    if not result.decisions:

        st.success(
            "🟢 **SYSTEM CLEAR** · "
            "No active vehicle assessments."
        )

        return

    runtime = st.session_state.runtime
    world_vehicles = (
        runtime.world_pipeline.get_world_vehicles()
        if runtime is not None
        else []
    )

    nearest_vehicle = None
    nearest_distance = None

    for vehicle in world_vehicles:

        if vehicle.position is None:
            continue

        x, y = vehicle.position
        distance = math.sqrt(x ** 2 + y ** 2)

        if nearest_distance is None or distance < nearest_distance:
            nearest_distance = distance
            nearest_vehicle = vehicle

    # A nearby vehicle is useful safety context even when
    # the collision-risk engine correctly classifies it as LOW.
    proximity_threshold = 10.0

    if nearest_vehicle is not None and nearest_distance <= proximity_threshold:

        vehicle_id = nearest_vehicle.vehicle_id

        situation = result.situations.get(vehicle_id)
        threat = result.threats.get(vehicle_id)
        alert = result.alerts.get(vehicle_id)

        motion = (
            situation.motion_relation.value
            if situation
            else "UNKNOWN"
        )

        relative_position = (
            situation.relative_position.value
            if situation
            else "UNKNOWN"
        )

        closest = (
            f"{threat.minimum_distance:.2f} m"
            if threat
            else "N/A"
        )

        ttc = (
            f"{threat.time_to_closest_approach:.2f} s"
            if threat
            else "N/A"
        )

        alert_level = (
            alert.alert_level.value
            if alert
            else "NONE"
        )

        st.info(
            f"🔵 **NEARBY VEHICLE — {vehicle_id}**  \n"
            f"{relative_position.replace('_', ' ').title()} · "
            f"{motion.replace('_', ' ').title()} · "
            f"Current distance **{nearest_distance:.2f} m** · "
            f"Closest approach **{closest}** · "
            f"TTC **{ttc}** · "
            f"Alert **{alert_level}**  \n"
            f"No elevated collision risk predicted."
        )

    else:

        st.success(
            "🟢 **SYSTEM CLEAR**  \n"
            "No elevated collision risk predicted."
        )


# ------------------------------------------------------------
# Primary threat
# ------------------------------------------------------------

def render_primary_threat(result, runtime):
    """Render the primary threat selected by the existing risk engine."""

    if result is None or not result.threats:
        return

    # Use the backend risk engine's existing primary-threat selection
    # instead of duplicating threat-priority logic in the UI.
    ordered_threats = sorted(
        result.threats.values(),
        key=lambda threat: (
            risk_priority(threat.risk_level),
            -threat.time_to_closest_approach
        ),
        reverse=True
    )

    primary_threat = get_primary_threat(
        ordered_threats
    )

    if primary_threat is None:
        return

    primary_vehicle_id = primary_threat.vehicle_id
    primary_decision = result.decisions.get(
        primary_vehicle_id
    )
    primary_situation = result.situations.get(
        primary_vehicle_id
    )
    primary_alert = result.alerts.get(
        primary_vehicle_id
    )
    primary_vehicle = runtime.world_pipeline.get_vehicle(
        primary_vehicle_id
    )

    # The final decision remains authoritative for the displayed
    # safety level because the decision layer may intentionally
    # escalate a deterministic risk assessment.
    primary_risk = (
        primary_decision.final_risk.value
        if primary_decision
        else primary_threat.risk_level.value
    )

    st.markdown(
        '<div class="section-title">Primary Threat</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        header_col1, header_col2 = st.columns([3, 1])

        with header_col1:

            st.markdown(
                f'<div class="vehicle-id">'
                f'{primary_vehicle_id}'
                f'</div>',
                unsafe_allow_html=True
            )

            if primary_situation:

                st.caption(
                    f"{primary_situation.relative_position.value} · "
                    f"{primary_situation.motion_relation.value} · "
                    f"{primary_situation.heading_relation.value}"
                )

        with header_col2:

            if primary_risk == "CRITICAL":
                st.error(primary_risk)
            elif primary_risk in {"HIGH", "MEDIUM"}:
                st.warning(primary_risk)
            else:
                st.success(primary_risk)

        detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)

        with detail_col1:

            distance = None

            if (
                primary_vehicle is not None
                and primary_vehicle.position is not None
            ):
                x, y = primary_vehicle.position
                distance = math.sqrt(x ** 2 + y ** 2)

            st.metric(
                "Distance",
                f"{distance:.2f} m" if distance is not None else "N/A"
            )

        with detail_col2:

            st.metric(
                "Closest Approach",
                f"{primary_threat.minimum_distance:.2f} m"
            )

        with detail_col3:

            st.metric(
                "Time to Closest",
                f"{primary_threat.time_to_closest_approach:.2f} s"
            )

        with detail_col4:

            st.metric(
                "Alert",
                (
                    primary_alert.alert_level.value
                    if primary_alert
                    else "NONE"
                )
            )

# ------------------------------------------------------------
# Risk evolution timeline
# ------------------------------------------------------------

def render_risk_timeline():
    history = st.session_state.risk_history

    if not history:
        return

    risk_score = {
        "LOW": 0,
        "MEDIUM": 1,
        "HIGH": 2,
        "CRITICAL": 3
    }

    chart_data = []

    for entry in history:
        chart_data.append(
            {
                "Simulation Time (s)": entry["time"],
                "Risk Level": risk_score.get(
                    entry["risk"],
                    0
                )
            }
        )

    if not chart_data:
        return

    st.markdown(
        '<div class="section-title">Risk Evolution</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Highest active threat level across the simulation."
    )

    import pandas as pd

    chart_df = pd.DataFrame(chart_data)

    chart_df = chart_df.set_index(
        "Simulation Time (s)"
    )

    st.line_chart(
        chart_df,
        y="Risk Level",
        height=220
    )

    st.caption(
        "Risk scale: 0 = LOW · 1 = MEDIUM · "
        "2 = HIGH · 3 = CRITICAL"
    )

# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------

if "selected_scenario" not in st.session_state:
    st.session_state.selected_scenario = "Multiple Vehicles"

if "runtime" not in st.session_state:
    scenario_factory = SCENARIOS[
        st.session_state.selected_scenario
    ]

    scenario = scenario_factory()

    st.session_state.scenario = scenario
    st.session_state.runtime = create_runtime(
        scenario
    )

if "cycle_result" not in st.session_state:
    st.session_state.cycle_result = None

if "simulation_time" not in st.session_state:
    st.session_state.simulation_time = 0.0

if "time_step" not in st.session_state:
    st.session_state.time_step = 0.5

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False

if "simulation_status" not in st.session_state:
    st.session_state.simulation_status = "Simulation ready"

if "risk_history" not in st.session_state:
    st.session_state.risk_history = []

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.markdown(
    '<div class="neuro-title">NeuroDrive</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="neuro-subtitle">'
    'Hardware-independent Vehicle-to-Vehicle safety intelligence'
    '</div>',
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:

    st.header("Simulation")

    selected_scenario = st.selectbox(
        "Traffic Scenario",
        list(SCENARIOS.keys()),
        index=list(SCENARIOS.keys()).index(
            st.session_state.selected_scenario
        )
    )

    st.caption(
        "Select a scenario and initialize the NeuroDrive "
        "processing pipeline."
    )

    if st.button(
        "Initialize Scenario",
        use_container_width=True
    ):

        scenario = SCENARIOS[
            selected_scenario
        ]()

        st.session_state.selected_scenario = (
            selected_scenario
        )

        st.session_state.scenario = scenario

        st.session_state.runtime = create_runtime(
            scenario
        )

        st.session_state.cycle_result = None
        st.session_state.simulation_time = 0.0
        st.session_state.simulation_running = False
        st.session_state.simulation_status = "Simulation ready"
        st.session_state.risk_history = []
        st.rerun()

    st.divider()

    st.subheader("System Pipeline")

    st.write("📡 V2V Communication")
    st.write("🎯 Vehicle Tracking")
    st.write("🌐 World Model")
    st.write("👁️ Perception")
    st.write("🔮 Prediction")
    st.write("⚠️ Risk Assessment")
    st.write("🧠 Decision Engine")
    st.write("🚨 Alert Engine")



@st.fragment(run_every="500ms")
def render_dashboard():
    if st.session_state.simulation_running:
        run_simulation_step()

    scenario = st.session_state.scenario
    runtime = st.session_state.runtime

    # Main controls

    control_col1, control_col2, control_col3 = st.columns(
        [1, 1, 2]
    )

    with control_col1:

        if st.button(
            "▶ Run Safety Cycle",
            type="primary",
            use_container_width=True
        ):

            # Build a fresh runtime so the current scenario
            # messages are processed exactly once.
            runtime = create_runtime(
                scenario
            )

            st.session_state.runtime = runtime

            st.session_state.cycle_result = (
                runtime.process_cycle(
                    ego_heading=scenario.ego.heading
                )
            )

    with control_col2:

        if st.button(
            "↻ Reset",
            use_container_width=True
        ):
    
            scenario = SCENARIOS[
                st.session_state.selected_scenario
            ]()

            st.session_state.scenario = scenario

            st.session_state.runtime = create_runtime(
                scenario
            )

            st.session_state.cycle_result = None
            st.session_state.simulation_time = 0.0
            st.session_state.simulation_running = False
            st.session_state.simulation_status = "Simulation ready"
            st.session_state.risk_history = []

            st.rerun()

    with control_col3:

        scenario_label = scenario.name.replace(
            "_", " "
        ).title()

        if hasattr(scenario, "frame_count"):
            scenario_label = (
                f"{scenario_label} — "
                f"Data Replay — "
                f"Frame {scenario.frame_index + 1}/"
                f"{scenario.frame_count}"
            )

        st.info(
            f"Active scenario: **{scenario_label}**"
        )

    # ------------------------------------------------------------
    # Live safety status
    # ------------------------------------------------------------

    render_live_safety_status(
        st.session_state.cycle_result
    )


    # ------------------------------------------------------------
    # Simulation controls
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">Simulation Controls</div>',
        unsafe_allow_html=True
    )

    sim_col1, sim_col2, sim_col3 = st.columns(
        [1, 1, 1]
    )

    with sim_col1:

        time_step = st.selectbox(
            "Time Step",
            options=[0.25, 0.5, 1.0],
            index=[0.25, 0.5, 1.0].index(
                st.session_state.time_step
            ),
            format_func=lambda value: f"{value:.2f} s"
        )

        st.session_state.time_step = time_step


    with sim_col2:

        if st.session_state.simulation_running:

            if st.button(
                "⏸ Pause",
                use_container_width=True
            ):
                st.session_state.simulation_running = False

        else:

            if st.button(
                "▶ Start",
                use_container_width=True
            ):
                st.session_state.simulation_running = True


    with sim_col3:

        if st.button(
            "⏭ Step Simulation",
            use_container_width=True
        ):

            st.session_state.simulation_running = False

            run_simulation_step()
    if st.session_state.simulation_status == "Collision point reached — simulation paused":

        st.warning(
            "⚠️ Collision point reached — simulation automatically paused."
        )

    elif st.session_state.simulation_running:

        st.caption("● Simulation running")

    else:

        st.caption("Simulation paused")


    # ------------------------------------------------------------
    # Ego vehicle
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">Ego Vehicle</div>',
        unsafe_allow_html=True
    )

    ego_col1, ego_col2, ego_col3, ego_col4 = st.columns(4)

    with ego_col1:
        st.metric(
            "Speed",
            f"{scenario.ego.speed:.1f} km/h"
        )

    with ego_col2:
        st.metric(
            "Heading",
            f"{scenario.ego.heading:.1f}°"
        )

    with ego_col3:
        st.metric(
            "Velocity",
            f"({scenario.ego.velocity[0]:.1f}, "
            f"{scenario.ego.velocity[1]:.1f}) m/s"
        )

    with ego_col4:
        st.metric(
            "Tracked Vehicles",
            (
                len(st.session_state.cycle_result.updated_vehicles)
                if st.session_state.cycle_result
                else 0
            )
        )

    # Dataset replay metadata
    if hasattr(scenario, "dataset"):
        st.caption(
            f"Trajectory replay — "
            f"{scenario.dataset.vehicle_count} vehicles — "
            f"{scenario.frame_count} frames — "
            f"{scenario.dataset.duration:.0f}s duration"
        )

    # ------------------------------------------------------------
    # 2D traffic view
    # ------------------------------------------------------------

    st.markdown(
        '<div class="section-title">V2V Traffic View</div>',
        unsafe_allow_html=True
    )

    render_traffic_view(
        scenario=scenario,
        result=st.session_state.cycle_result,
        runtime=runtime
    )
    render_primary_threat(
        result=st.session_state.cycle_result,
        runtime=runtime
    )
    render_risk_timeline()

    # ------------------------------------------------------------
    # Runtime result
    # ------------------------------------------------------------

    result = st.session_state.cycle_result


    # ------------------------------------------------------------
    # Live vehicle telemetry
    # ------------------------------------------------------------

    if result is not None:

        st.markdown(
            '<div class="section-title">Live Vehicle Telemetry</div>',
            unsafe_allow_html=True
        )

        telemetry_rows = []

        for vehicle in runtime.world_pipeline.get_world_vehicles():

            vehicle_id = vehicle.vehicle_id

            situation = result.situations.get(
                vehicle_id
            )

            threat = result.threats.get(
                vehicle_id
            )

            decision = result.decisions.get(
                vehicle_id
            )

            if vehicle.position is not None:

                x = vehicle.position[0]
                y = vehicle.position[1]

            else:

                x = None
                y = None

            if vehicle.velocity is not None:

                vx = vehicle.velocity[0]
                vy = vehicle.velocity[1]

            else:

                vx = None
                vy = None

            distance = None

            if x is not None and y is not None:

                distance = math.sqrt(
                    x ** 2 + y ** 2
                )

            telemetry_rows.append(
                {
                    "Vehicle": vehicle_id,
                    "Position (m)": (
                        f"({x:.2f}, {y:.2f})"
                        if x is not None
                        else "N/A"
                    ),
                    "Velocity (m/s)": (
                        f"({vx:.2f}, {vy:.2f})"
                        if vx is not None
                        else "N/A"
                    ),
                    "Distance (m)": (
                        f"{distance:.2f}"
                        if distance is not None
                        else "N/A"
                    ),
                    "Closest Approach (m)": (
                        f"{threat.minimum_distance:.2f}"
                        if threat
                        else "N/A"
                    ),
                    "Time to Closest (s)": (
                        f"{threat.time_to_closest_approach:.2f}"
                        if threat
                        else "N/A"
                    ),
                    "Relative Position": (
                        situation.relative_position.value
                        if situation
                        else "N/A"
                    ),
                    "Motion": (
                        situation.motion_relation.value
                        if situation
                        else "N/A"
                    ),
                    "Risk": (
                        decision.final_risk.value
                        if decision
                        else "N/A"
                    )
                }
            )

        st.dataframe(
            telemetry_rows,
            use_container_width=True,
            hide_index=True
        )

    if result is None:

        st.markdown(
            '<div class="section-title">Safety Monitor</div>',
            unsafe_allow_html=True
        )

        st.info(
            "Run a safety cycle to process the selected "
            "scenario through the NeuroDrive backend."
        )

    else:

        # --------------------------------------------------------
        # High-level status
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Safety Monitor</div>',
            unsafe_allow_html=True
        )

        critical_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "CRITICAL"
        )

        high_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "HIGH"
        )

        medium_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "MEDIUM"
        )

        low_count = sum(
            1
            for decision in result.decisions.values()
            if decision.final_risk.value == "LOW"
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:
            st.metric("CRITICAL", critical_count)

        with metric2:
            st.metric("HIGH", high_count)

        with metric3:
            st.metric("MEDIUM", medium_count)

        with metric4:
            st.metric("LOW", low_count)

        # --------------------------------------------------------
        # Vehicle assessments
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Vehicle Assessments</div>',
            unsafe_allow_html=True
        )

        for vehicle_id, decision in result.decisions.items():

            vehicle = runtime.world_pipeline.get_vehicle(
                vehicle_id
            )

            situation = result.situations.get(
                vehicle_id
            )

            threat = result.threats.get(
                vehicle_id
            )

            alert = result.alerts.get(
                vehicle_id
            )

            with st.container(border=True):

                header_col1, header_col2 = st.columns(
                    [3, 1]
                )

                with header_col1:

                    st.markdown(
                        f'<div class="vehicle-id">'
                        f'{vehicle_id}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    if situation:

                        st.caption(
                            f"{situation.relative_position.value} · "
                            f"{situation.motion_relation.value} · "
                            f"{situation.heading_relation.value}"
                        )

                with header_col2:

                    st.metric(
                        "Final Risk",
                        decision.final_risk.value
                    )

                detail1, detail2, detail3, detail4 = st.columns(4)

                with detail1:

                    if vehicle and vehicle.position:

                        distance = (
                            vehicle.position[0] ** 2
                            + vehicle.position[1] ** 2
                        ) ** 0.5

                        st.metric(
                            "Distance",
                            f"{distance:.2f} m"
                        )

                with detail2:

                    if threat:

                        st.metric(
                            "Closest Approach",
                            f"{threat.minimum_distance:.2f} m"
                        )

                with detail3:

                    if threat:

                        st.metric(
                            "Time to Closest",
                            f"{threat.time_to_closest_approach:.2f} s"
                        )

                with detail4:

                    if alert:

                        st.metric(
                            "Alert",
                            alert.alert_level.value
                        )

        # --------------------------------------------------------
        # Backend pipeline summary
        # --------------------------------------------------------

        st.markdown(
            '<div class="section-title">Runtime Summary</div>',
            unsafe_allow_html=True
        )

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.metric(
                "Vehicles Updated",
                len(result.updated_vehicles)
            )

        with summary_col2:

            st.metric(
                "Vehicles Removed",
                len(result.removed_vehicles)
            )

        with summary_col3:

            st.metric(
                "Active Threat Assessments",
                len(result.threats)
            )
render_dashboard()